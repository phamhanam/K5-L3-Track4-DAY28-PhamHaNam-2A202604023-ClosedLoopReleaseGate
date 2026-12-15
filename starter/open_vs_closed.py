"""CP2 · Vòng hở (Open-Loop) so với Vòng kín (Closed-Loop) và hiện tượng đảo ngược bảng xếp hạng."""
from __future__ import annotations

import numpy as np


def closed_loop_score(episode: dict) -> float:
    """Tính điểm lái vòng kín của một lượt chạy theo quy tắc tiến độ nhân hệ số phạt."""
    if bool(episode.get("collided", False)):
        return 0.0
    prog = float(np.clip(episode.get("progress", 0.0), 0.0, 1.0))
    stop_v = int(episode.get("stop_line_violations", 0))
    near_m = int(episode.get("near_misses", 0))
    hard_b = int(episode.get("hard_brakes", 0))
    penalty = (0.7 ** stop_v) * (0.8 ** near_m) * (0.9 ** hard_b)
    return float(prog * penalty)


def open_loop_ade(pred_trajs: np.ndarray, gt_trajs: np.ndarray) -> float:
    """Tính sai số dịch chuyển trung bình vòng hở (L2 / ADE) qua N cửa sổ và H mốc thời gian."""
    pred = np.asarray(pred_trajs, dtype=float)
    gt = np.asarray(gt_trajs, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred_trajs {pred.shape} vs gt_trajs {gt.shape}")
    if pred.size == 0:
        return 0.0
    if pred.ndim <= 2:
        errs = np.abs(pred - gt)
    elif pred.ndim == 3:
        errs = np.linalg.norm(pred - gt, axis=-1)
    else:
        raise ValueError(f"Expected 2D (N, H) or 3D (N, H, D) trajectories, got shape {pred.shape}")
    return float(np.mean(errs))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Gán hạng 1..K theo giá trị tăng dần (xử lý giá trị trùng bằng hạng trung bình)."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(values[order[j + 1]] - values[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def rank_reversal_summary(
    open_loop_l2: dict[str, float],
    closed_loop_scores: dict[str, float],
) -> dict:
    """Đối chiếu bảng xếp hạng vòng hở (L2 nhỏ nhất = hạng 1) với vòng kín (điểm lớn nhất = hạng 1)."""
    planners = sorted(set(open_loop_l2.keys()) & set(closed_loop_scores.keys()))
    if not planners:
        return {
            "open_loop_ranking": [],
            "closed_loop_ranking": [],
            "open_loop_winner": "",
            "closed_loop_winner": "",
            "winner_reversed": False,
            "spearman_goodness_corr": 0.0,
        }

    open_loop_ranking = sorted(planners, key=lambda p: (float(open_loop_l2[p]), p))
    closed_loop_ranking = sorted(planners, key=lambda p: (-float(closed_loop_scores[p]), p))
    open_loop_winner = open_loop_ranking[0]
    closed_loop_winner = closed_loop_ranking[0]

    if len(planners) < 2:
        corr = 0.0
    else:
        open_vals = np.array([open_loop_l2[p] for p in planners], dtype=float)
        closed_vals = np.array([-closed_loop_scores[p] for p in planners], dtype=float)
        r_open = _average_ranks(open_vals)
        r_closed = _average_ranks(closed_vals)
        ro = r_open - np.mean(r_open)
        rc = r_closed - np.mean(r_closed)
        denom = float(np.sqrt(np.sum(ro ** 2) * np.sum(rc ** 2)))
        corr = float(np.clip(np.sum(ro * rc) / denom, -1.0, 1.0)) if denom > 1e-12 else 0.0

    return {
        "open_loop_ranking": open_loop_ranking,
        "closed_loop_ranking": closed_loop_ranking,
        "open_loop_winner": open_loop_winner,
        "closed_loop_winner": closed_loop_winner,
        "winner_reversed": bool(open_loop_winner != closed_loop_winner),
        "spearman_goodness_corr": corr,
    }
