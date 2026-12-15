"""CP4 · Đếm thành công đúng thống kê (Wilson CI, Quy tắc 3/N, Chạy cặp) và Chẩn đoán nút thắt (Oracle Substitution)."""
from __future__ import annotations

from functools import cmp_to_key
import math
import numpy as np


def rule_of_three_upper_bound(n_runs: int, alpha: float = 0.05) -> float:
    """Cận trên tin cậy (1 - alpha) của xác suất va chạm khi chạy `n_runs` lượt độc lập đều KHÔNG va chạm."""
    if n_runs <= 0:
        raise ValueError("n_runs phải nguyên dương")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha phải nằm trong (0, 1)")
    return float(1.0 - (alpha ** (1.0 / n_runs)))


def wilson_interval(k_success: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson cho tỷ lệ thành công `k_success / n_total`."""
    if n_total <= 0:
        raise ValueError("n_total phải nguyên dương")
    if k_success < 0 or k_success > n_total:
        raise ValueError("k_success phải nằm trong [0, n_total]")

    p_hat = k_success / n_total
    z2 = z * z
    denom = 1.0 + z2 / n_total
    center = (p_hat + z2 / (2.0 * n_total)) / denom
    half = (z / denom) * math.sqrt(p_hat * (1.0 - p_hat) / n_total + z2 / (4.0 * n_total * n_total))
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def paired_rollout_diff(v1_pass: np.ndarray, v2_pass: np.ndarray) -> dict:
    """Lập bảng đối chiếu 2×2 khi chạy v1 và v2 trên đúng cùng N kịch bản/seed."""
    v1 = np.asarray(v1_pass, dtype=bool).ravel()
    v2 = np.asarray(v2_pass, dtype=bool).ravel()
    if len(v1) != len(v2):
        raise ValueError(f"Length mismatch: v1_pass ({len(v1)}) vs v2_pass ({len(v2)})")

    n_pairs = len(v1)
    both_pass = int(np.sum(v1 & v2))
    v1_only = int(np.sum(v1 & ~v2))
    v2_only = int(np.sum(~v1 & v2))
    both_fail = int(np.sum(~v1 & ~v2))
    discordant_pairs = int(v1_only + v2_only)
    net_gain_rate = float((v2_only - v1_only) / n_pairs) if n_pairs > 0 else 0.0

    return {
        "n_pairs": int(n_pairs),
        "both_pass": both_pass,
        "v1_only": v1_only,
        "v2_only": v2_only,
        "both_fail": both_fail,
        "discordant_pairs": discordant_pairs,
        "net_gain_rate": net_gain_rate,
    }


def oracle_bottleneck_attribution(base_rate: float, oracle_rates: dict[str, float]) -> dict:
    """Tìm nút thắt cổ chai lớn nhất bằng phép thay thế từng khối bằng đáp án chuẩn (Oracle Substitution)."""
    if not oracle_rates:
        return {"gains": {}, "top_bottleneck": "", "top_gain": 0.0}

    raw_gains = {str(k): float(v) - float(base_rate) for k, v in oracle_rates.items()}

    def _cmp(a: tuple[str, float], b: tuple[str, float]) -> int:
        ka, ga = a
        kb, gb = b
        if abs(ga - gb) <= 1e-12:
            return -1 if ka < kb else (1 if ka > kb else 0)
        return -1 if ga > gb else 1

    sorted_items = sorted(raw_gains.items(), key=cmp_to_key(_cmp))
    gains = dict(sorted_items)
    top_bottleneck, top_gain = sorted_items[0]
    return {
        "gains": gains,
        "top_bottleneck": top_bottleneck,
        "top_gain": float(top_gain),
    }


def scene_cluster_bootstrap_ci(
    ep_success: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 400,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Khoảng tin cậy Bootstrap theo cụm cảnh (Scene-Cluster Bootstrap)."""
    ep = np.asarray(ep_success, dtype=float).ravel()
    cids = np.asarray(cluster_ids).ravel()
    if len(ep) != len(cids):
        raise ValueError(f"Length mismatch: ep_success ({len(ep)}) vs cluster_ids ({len(cids)})")
    if len(ep) == 0:
        raise ValueError("ep_success must not be empty")
    if n_boot <= 0:
        raise ValueError("n_boot phải nguyên dương")

    uniq = np.unique(cids)
    n_clusters = len(uniq)
    cluster_sums = {c: float(np.sum(ep[cids == c])) for c in uniq}
    cluster_counts = {c: int(np.sum(cids == c)) for c in uniq}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled = rng.choice(uniq, size=n_clusters, replace=True)
        total_sum = sum(cluster_sums[c] for c in sampled)
        total_cnt = sum(cluster_counts[c] for c in sampled)
        boot_means[b] = total_sum / total_cnt

    low, high = np.percentile(boot_means, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return (float(low), float(high))
