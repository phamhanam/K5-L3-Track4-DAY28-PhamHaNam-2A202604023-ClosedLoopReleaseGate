"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi."""
    return float(success_0ms) - float(success_200ms)


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo."""
    rules = {
        "R1_replay_reproducible": bool(evidence["manifest_valid"]) and bool(evidence["replay_within_tol"]),
        "R2_realtime_latency": float(evidence["frame_drop_rate"]) <= float(thresholds["max_frame_drop_rate"]),
        "R3_slice_non_regression": float(evidence["min_slice_delta"]) >= -float(thresholds["max_slice_regression"]),
        "R4_closed_loop_wilson": float(evidence["closed_loop_wilson_low"]) >= float(thresholds["min_wilson_low"]),
        "R5_scenario_grid_safety": float(evidence["reactive_grid_crash_rate"]) <= float(thresholds["max_grid_crash_rate"]),
        "R6_latency_robustness": float(evidence["stress_200ms_success"]) >= float(thresholds["min_stress_200ms_success"]),
    }
    failed_rules = [name for name, ok in rules.items() if not ok]
    passed_all = len(failed_rules) == 0

    rollback = (
        float(evidence["min_slice_delta"]) < float(thresholds["rollback_slice_delta"])
        or float(evidence["reactive_grid_crash_rate"]) > float(thresholds["rollback_crash_rate"])
    )
    if rollback:
        decision = "ROLLBACK"
    elif passed_all:
        decision = "PROMOTE"
    else:
        decision = "HOLD"

    return {
        "passed_all": passed_all,
        "rules": rules,
        "failed_rules": failed_rules,
        "decision": decision,
    }


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên."""
    promoted_candidates: list[str] = []
    blocked_candidates: list[str] = []

    for name, rep in candidate_reports.items():
        if rep["gate"]["decision"] == "PROMOTE":
            promoted_candidates.append(name)
        else:
            blocked_candidates.append(name)

    if promoted_candidates:
        max_wilson = max(float(candidate_reports[c]["closed_loop_wilson_low"]) for c in promoted_candidates)
        tied_best = sorted(
            c
            for c in promoted_candidates
            if abs(float(candidate_reports[c]["closed_loop_wilson_low"]) - max_wilson) <= 1e-12
        )
        selected_candidate = tied_best[0]
        action = "PROMOTE"
    else:
        selected_candidate = "keep_v1"
        action = "HOLD_ALL"

    return {
        "selected_candidate": selected_candidate,
        "action": action,
        "promoted_candidates": promoted_candidates,
        "blocked_candidates": blocked_candidates,
    }


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP` trên tập tuning."""
    ttc_grid = [0.8, 1.1, 1.4, 1.8, 2.4]
    brake_grid = [1.6, 2.0, 2.3]

    best_ttc = ttc_grid[0]
    best_brk = brake_grid[0]
    best_cr = float("inf")
    best_ms = -float("inf")
    initialized = False

    for ttc in ttc_grid:
        for brk in brake_grid:
            collisions = 0
            scores: list[float] = []
            for sc in tuning_scenarios:
                ep = run_episode_fn(
                    "PercMLP",
                    sc,
                    follower_mode="reactive",
                    shield_ttc_s=float(ttc),
                    shield_brake=float(brk),
                )
                collided = bool(ep.get("collided", False))
                if collided:
                    collisions += 1
                    scores.append(0.0)
                else:
                    prog = float(np.clip(ep.get("progress", 0.0), 0.0, 1.0))
                    near_m = int(ep.get("near_misses", 0))
                    hard_b = int(ep.get("hard_brakes", 0))
                    scores.append(prog * (0.8 ** near_m) * (0.9 ** hard_b))

            n_sc = len(tuning_scenarios)
            cr = float(collisions / n_sc) if n_sc > 0 else 0.0
            ms = float(np.mean(scores)) if n_sc > 0 else 0.0

            is_better = False
            if not initialized:
                is_better = True
            elif cr < best_cr - 1e-9:
                is_better = True
            elif abs(cr - best_cr) <= 1e-9 and ms > best_ms + 1e-9:
                is_better = True

            if is_better:
                initialized = True
                best_ttc = float(ttc)
                best_brk = float(brk)
                best_cr = cr
                best_ms = ms

    return {
        "shield_ttc_s": best_ttc,
        "shield_brake": best_brk,
        "tuning_collision_rate": best_cr,
        "tuning_mean_score": best_ms,
    }


def safe_policy_action(obs: dict) -> float:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế hàm điều khiển vòng kín an toàn cho robot."""
    v_ego = float(obs.get("v_ego", 0.0))
    v_cruise = float(obs.get("v_cruise", 1.85))
    obs_gap = obs.get("obs_gap")
    obs_v_lead = obs.get("obs_v_lead")
    obs_age_s = max(0.0, float(obs.get("obs_age_s", 0.0)))
    est_delay_s = max(0.0, float(obs.get("est_delay_s", 0.10)))
    road_wet = bool(obs.get("road_wet", False))

    a_cruise = float(np.clip(2.0 * (v_cruise - v_ego), -1.75, 1.0))

    if obs_gap is None:
        if obs_age_s > 0.35:
            v_blind = min(v_cruise, max(1.0, 0.85 * v_cruise))
            a_cmd = min(a_cruise, 1.4 * (v_blind - v_ego))
        elif obs_age_s > 0.20:
            a_cmd = min(a_cruise, 0.2)
        else:
            a_cmd = a_cruise
        return float(np.clip(a_cmd, -2.4, 1.0))

    gap = float(obs_gap)
    v_lead = float(obs_v_lead) if obs_v_lead is not None else 0.0
    v_lead_pos = max(0.0, v_lead)

    brake_eff_est = 0.55 if road_wet else 0.95
    tau_act = est_delay_s + 0.05
    noise_margin = 0.12 if road_wet else 0.08

    gap_eff = (
        gap
        - max(0.0, v_ego - 0.5 * v_lead_pos) * obs_age_s
        - v_ego * tau_act
        + 0.5 * v_lead_pos * tau_act
        - noise_margin
    )

    gap_min = (0.45 if road_wet else 0.35) + 0.25 * obs_age_s
    time_headway = 0.90 if road_wet else 0.72
    v_headway = max(0.0, (gap_eff - gap_min) / time_headway)
    if v_lead > v_ego + 0.05 and gap > 0.55:
        v_target = min(v_cruise, max(v_headway, min(v_lead - 0.05, v_cruise)))
    else:
        v_target = min(v_cruise, v_headway)
    a_follow = float(np.clip(1.6 * (v_target - v_ego), -1.75, 1.0))

    s_floor = 0.40 if road_wet else 0.30
    lead_stop_dist = (v_lead_pos ** 2) / (2.0 * 3.0)
    avail_dist = gap_eff + lead_stop_dist - s_floor

    if v_ego <= 0.03 and v_lead >= 0.0:
        a_kin_cmd = 0.0
    elif avail_dist <= 0.05:
        a_kin_cmd = -2.4
    else:
        a_req_exec = (v_ego ** 2) / (2.0 * avail_dist)
        if not road_wet and a_req_exec <= 1.70:
            a_kin_cmd = -min(1.85, a_req_exec / brake_eff_est)
        else:
            a_kin_cmd = -min(2.4, a_req_exec / brake_eff_est)

    v_close = v_ego - v_lead
    a_ttc_cmd = 1.0
    if v_close > 0.05:
        ttc_est = max(0.0, gap - max(0.0, v_close) * obs_age_s) / v_close
        ttc_thresh = (1.05 if road_wet else 0.80) + est_delay_s
        if ttc_est < 0.70:
            a_ttc_cmd = -2.4
        elif ttc_est < ttc_thresh:
            ratio = (ttc_thresh - ttc_est) / max(0.15, ttc_thresh - 0.70)
            max_soft = 2.4 if road_wet else 1.85
            a_ttc_cmd = -min(max_soft, 0.8 + ratio * (max_soft - 0.8))

    a_cmd = min(a_cruise, a_follow, a_kin_cmd, a_ttc_cmd)
    return float(np.clip(a_cmd, -2.4, 1.0))
