"""CP1 · Phát lại nhật ký (Log Replay): thẻ kê khai, so khớp có dung sai, trễ thời gian thực và kiểm toán lát cắt."""
from __future__ import annotations

import numpy as np

REQUIRED_MANIFEST_KEYS = ("run_id", "log_sha256", "code_commit", "model_sha256", "calib_id", "seed")


def realtime_drop_rate(latencies_ms: np.ndarray, budget_ms: float = 33.3) -> float:
    """Tính tỷ lệ khung hình bị rớt (vượt ngân sách chu kỳ thời gian thực, mặc định 33.3 ms ở 30 Hz)."""
    lat = np.asarray(latencies_ms, dtype=float).ravel()
    if len(lat) == 0:
        return 0.0
    return float(np.mean(lat > budget_ms))


def validate_manifest(manifest: dict) -> dict:
    """Kiểm tra thẻ kê khai lần chạy (run manifest) có đủ 6 trường bắt buộc trong REQUIRED_MANIFEST_KEYS."""
    missing: list[str] = []
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            missing.append(key)
            continue
        val = manifest[key]
        if val is None or (isinstance(val, str) and len(val.strip()) == 0):
            missing.append(key)
    return {"valid": len(missing) == 0, "missing": missing}


def compare_replay_outputs(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    atol: float = 1e-4,
) -> dict:
    """So khớp hai lần phát lại cùng nhật ký có dung sai số thực `atol`."""
    ref = np.asarray(ref_scores, dtype=float)
    new = np.asarray(new_scores, dtype=float)
    if ref.shape != new.shape:
        raise ValueError(f"Shape mismatch: ref_scores {ref.shape} vs new_scores {new.shape}")
    if ref.size == 0:
        return {"within_tol": True, "max_abs_diff": 0.0, "mismatch_ratio": 0.0}

    diff = np.abs(new - ref)
    return {
        "within_tol": bool(np.all(diff <= atol)),
        "max_abs_diff": float(np.max(diff)),
        "mismatch_ratio": float(np.mean(diff > atol)),
    }


def perception_slice_diff(
    v1_recalls: dict[str, float],
    v2_recalls: dict[str, float],
    max_regression: float = 0.02,
) -> dict:
    """So sánh Recall từng lát cắt khi chỉ đổi khối nhận thức trên kho log phát lại."""
    common_keys = sorted(set(v1_recalls.keys()) & set(v2_recalls.keys()))
    deltas = {k: float(v2_recalls[k] - v1_recalls[k]) for k in common_keys}
    if not deltas:
        return {
            "deltas": {},
            "min_delta": 0.0,
            "regressed_slices": [],
            "mean_delta": 0.0,
        }

    vals = list(deltas.values())
    regressed_slices = sorted(k for k, d in deltas.items() if d < -max_regression)
    return {
        "deltas": deltas,
        "min_delta": float(min(vals)),
        "regressed_slices": regressed_slices,
        "mean_delta": float(np.mean(vals)),
    }
    