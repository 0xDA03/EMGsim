"""Physical Visit-1 / Visit-2 test-retest perturbations on a fixed neuromuscular anatomy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
from pathlib import Path
import time

import numpy as np
import torch

from .cmap import CMAPScanConfig, compute_scan_summary_metrics, simulate_cmap_scan
from .device import device_summary, get_device
from .emg import ElectrodeArray
from .io import save_run
from .muscle import MuscleFibers, build_muscle, select_display_fibers
from .nerve import MotorNerve, build_nerve
from .pool import MotorUnitPool, build_pool
from .presets import MusclePreset, get_preset
from .recording import RecordingConfig
from .remodeling import ALSConfig, apply_als_remodeling


@dataclass(frozen=True)
class RetestPerturbationConfig:
    """Physical Visit-1 / Visit-2 repositioning, contact-impedance, and noise perturbation scales."""

    g1_dx_frac_len: float = 0.06
    g1_dz_frac_rad: float = 0.24
    g1_dx_mm: float | None = None  # shift of the recording electrode along the fibers; replaces the fraction above
    g1_dz_mm: float | None = None  # shift across the fibers
    g2_dx_mm: float = 3.0
    g2_dz_mm: float = 2.0
    cathode_dx_mm: float = 3.5
    cathode_dy_mm: float = 0.65
    cathode_dz_mm: float = 1.4
    sigma_r_log_sd: float = 0.13
    thresh_scale_log_sd: float = 0.14
    noise_log_sd: float = 0.22
    redraw_nodes: bool = True  # a re-placed cathode lines up differently with each axon's nodes
    gray_zone_log_sd: float = 0.0  # visit-to-visit change in every axon's gray-zone width
    wobble_mean: float = 0.0  # typical shared pulse-to-pulse jitter (fraction of the current)
    wobble_log_sd: float = 0.6
    symmetric_visits: bool = True
    seed: int = 1042


@dataclass(frozen=True)
class RetestPerturbation:
    """Sampled physical Visit-2 perturbation relative to Visit 1."""

    g1_offset_xz_mm: tuple[float, float]
    g2_offset_xz_mm: tuple[float, float]
    cathode_offset_xyz_mm: tuple[float, float, float]
    sigma_r_S_m: float
    thresh_scale: float
    recording_cfg: RecordingConfig
    scan_cfg: CMAPScanConfig


def _safe_pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return Pearson correlation on 1D tensors, falling back to 1.0 if degenerate."""
    if a.numel() <= 1 or b.numel() <= 1:
        return 1.0
    a0 = a.float() - a.float().mean()
    b0 = b.float() - b.float().mean()
    denom = float((torch.linalg.norm(a0) * torch.linalg.norm(b0)).item())
    if denom <= 1e-12:
        return 1.0
    corr = float((torch.dot(a0, b0) / denom).item())
    return max(-1.0, min(1.0, corr))


def sample_retest_perturbation(
    preset: MusclePreset,
    base_rec_cfg: RecordingConfig,
    base_scan_cfg: CMAPScanConfig,
    config: RetestPerturbationConfig = RetestPerturbationConfig(),
    rng: np.random.Generator | None = None,
) -> RetestPerturbation:
    """Sample realistic Visit-2 electrode, cathode, volume-conductor, and noise shifts."""
    r = rng if rng is not None else np.random.default_rng(config.seed)

    g1_dx_sd = min(6.5, max(2.2, config.g1_dx_frac_len * preset.nerve_cfg.muscle_length_mm))
    g1_dz_sd = min(4.0, max(1.6, config.g1_dz_frac_rad * preset.nerve_cfg.muscle_radius_mm))
    if config.g1_dx_mm is not None:
        g1_dx_sd = config.g1_dx_mm
    if config.g1_dz_mm is not None:
        g1_dz_sd = config.g1_dz_mm

    g2_dx = float(np.clip(r.normal(0.0, config.g2_dx_mm), -2.2 * config.g2_dx_mm, 2.2 * config.g2_dx_mm))
    g2_dz = float(np.clip(r.normal(0.0, config.g2_dz_mm), -2.2 * config.g2_dz_mm, 2.2 * config.g2_dz_mm))

    g1_dx_raw = float(np.clip(r.normal(0.0, g1_dx_sd), -2.2 * g1_dx_sd, 2.2 * g1_dx_sd))
    max_g1_dx = (preset.g2_x_mm + g2_dx - 12.0) - preset.g1_x_mm
    g1_dx = min(g1_dx_raw, max_g1_dx)
    g1_dz = float(np.clip(r.normal(0.0, g1_dz_sd), -2.2 * g1_dz_sd, 2.2 * g1_dz_sd))

    cath_dx = float(
        np.clip(r.normal(0.0, config.cathode_dx_mm), -2.2 * config.cathode_dx_mm, 2.2 * config.cathode_dx_mm)
    )
    cath_dy = float(
        np.clip(
            r.normal(0.0, config.cathode_dy_mm),
            -0.55 * preset.cathode_depth_mm,
            0.85 * preset.cathode_depth_mm,
        )
    )
    cath_dz = float(
        np.clip(r.normal(0.0, config.cathode_dz_mm), -2.2 * config.cathode_dz_mm, 2.2 * config.cathode_dz_mm)
    )

    sigma_r = float(np.clip(preset.sigma_r_S_m * math.exp(float(r.normal(0.0, config.sigma_r_log_sd))), 0.020, 0.45))
    thresh_scale = float(np.clip(math.exp(float(r.normal(0.0, config.thresh_scale_log_sd))), 0.65, 1.55))

    def _jitter_pos(val: float, hi: float) -> float:
        return float(np.clip(val * math.exp(float(r.normal(0.0, config.noise_log_sd))), 0.0, hi))

    visit2_scan_drift = (
        float(np.clip(base_rec_cfg.scan_drift_amp * math.exp(float(r.normal(0.0, 0.35))), 0.0, 0.05))
        if base_rec_cfg.scan_drift_amp > 0.0
        else 0.0
    )

    evoked_scale = math.exp(float(r.normal(0.0, config.noise_log_sd)))
    visit2_rec_cfg = replace(
        base_rec_cfg,
        drift_rms_uV=_jitter_pos(base_rec_cfg.drift_rms_uV, 160.0),
        hum60_rms_uV=_jitter_pos(base_rec_cfg.hum60_rms_uV, 50.0),
        white_rms_uV=_jitter_pos(base_rec_cfg.white_rms_uV, 50.0),
        artifact_peak_mV_per_mA=_jitter_pos(base_rec_cfg.artifact_peak_mV_per_mA, 3.0),
        bg_emg_prob=float(np.clip(base_rec_cfg.bg_emg_prob * math.exp(float(r.normal(0.0, 0.35))), 0.0, 0.90)),
        twitch_jitter_rel=float(np.clip(base_rec_cfg.twitch_jitter_rel * evoked_scale, 0.001, 0.018))
        if base_rec_cfg.twitch_jitter_rel > 0.0
        else 0.0,
        evoked_noise_uV=float(np.clip(base_rec_cfg.evoked_noise_uV * evoked_scale, 0.0, 250.0)),
        scan_drift_amp=visit2_scan_drift,
        seed=int(r.integers(1, 2**31 - 1)),
    )
    visit2_scan_cfg = replace(
        base_scan_cfg,
        seed=int(r.integers(1, 2**31 - 1)),
    )
    if not config.redraw_nodes:
        visit2_scan_cfg = replace(visit2_scan_cfg, threshold_seed=config.seed)
    if config.gray_zone_log_sd > 0.0:
        gray = math.exp(float(r.normal(0.0, config.gray_zone_log_sd)))
        visit2_scan_cfg = replace(visit2_scan_cfg, rel_spread_mean=visit2_scan_cfg.rel_spread_mean * gray)
    if config.wobble_mean > 0.0:
        wobble = config.wobble_mean * math.exp(float(r.normal(0.0, config.wobble_log_sd)))
        visit2_scan_cfg = replace(visit2_scan_cfg, shared_wobble=wobble)

    return RetestPerturbation(
        g1_offset_xz_mm=(g1_dx, g1_dz),
        g2_offset_xz_mm=(g2_dx, g2_dz),
        cathode_offset_xyz_mm=(cath_dx, cath_dy, cath_dz),
        sigma_r_S_m=sigma_r,
        thresh_scale=thresh_scale,
        recording_cfg=visit2_rec_cfg,
        scan_cfg=visit2_scan_cfg,
    )


def simulate_retest_pair(
    pool: MotorUnitPool,
    nerve: MotorNerve,
    muscle: MuscleFibers,
    preset: MusclePreset,
    fs_hz: int = 10_000,
    config: CMAPScanConfig = CMAPScanConfig(),
    recording_cfg: RecordingConfig | None = None,
    fiber_delay_ms: torch.Tensor | None = None,
    fiber_radius_mm: torch.Tensor | None = None,
    expansion_ratio: torch.Tensor | None = None,
    als_rs_boost: float | None = None,
    retest_cfg: RetestPerturbationConfig = RetestPerturbationConfig(),
    rng: np.random.Generator | None = None,
    config2: CMAPScanConfig | None = None,
) -> dict[str, object]:
    """Simulate a physical Visit-1 / Visit-2 CMAP scan pair on the exact same anatomy."""
    base_rec = recording_cfg if recording_cfg is not None else preset.recording_cfg
    r = rng if rng is not None else np.random.default_rng(retest_cfg.seed)

    pert1: RetestPerturbation | None = None
    if retest_cfg.symmetric_visits:
        pert1 = sample_retest_perturbation(
            preset,
            base_rec_cfg=base_rec,
            base_scan_cfg=config,
            config=retest_cfg,
            rng=r,
        )
        res1 = simulate_cmap_scan(
            pool,
            nerve,
            muscle,
            preset,
            fs_hz=fs_hz,
            config=pert1.scan_cfg,
            recording_cfg=pert1.recording_cfg,
            fiber_delay_ms=fiber_delay_ms,
            fiber_radius_mm=fiber_radius_mm,
            expansion_ratio=expansion_ratio,
            als_rs_boost=als_rs_boost,
            g1_offset_xz_mm=pert1.g1_offset_xz_mm,
            g2_offset_xz_mm=pert1.g2_offset_xz_mm,
            cathode_offset_xyz_mm=pert1.cathode_offset_xyz_mm,
            sigma_r_S_m=pert1.sigma_r_S_m,
            thresh_scale=pert1.thresh_scale,
        )
        m1_cfg = pert1.scan_cfg
    else:
        res1 = simulate_cmap_scan(
            pool,
            nerve,
            muscle,
            preset,
            fs_hz=fs_hz,
            config=config,
            recording_cfg=base_rec,
            fiber_delay_ms=fiber_delay_ms,
            fiber_radius_mm=fiber_radius_mm,
            expansion_ratio=expansion_ratio,
            als_rs_boost=als_rs_boost,
        )
        m1_cfg = config

    pert2 = sample_retest_perturbation(
        preset,
        base_rec_cfg=base_rec,
        base_scan_cfg=config2 if config2 is not None else config,
        config=retest_cfg,
        rng=r,
    )

    res2 = simulate_cmap_scan(
        pool,
        nerve,
        muscle,
        preset,
        fs_hz=fs_hz,
        config=pert2.scan_cfg,
        recording_cfg=pert2.recording_cfg,
        fiber_delay_ms=fiber_delay_ms,
        fiber_radius_mm=fiber_radius_mm,
        expansion_ratio=expansion_ratio,
        als_rs_boost=als_rs_boost,
        g1_offset_xz_mm=pert2.g1_offset_xz_mm,
        g2_offset_xz_mm=pert2.g2_offset_xz_mm,
        cathode_offset_xyz_mm=pert2.cathode_offset_xyz_mm,
        sigma_r_S_m=pert2.sigma_r_S_m,
        thresh_scale=pert2.thresh_scale,
    )

    m1 = compute_scan_summary_metrics(
        res1["stimuli_mA"],
        res1["cmap_neg_peak_mV"],
        res1["cmap_p2p_mV"],
        res1["cmap_area_mV_ms"],
        res1["scalar_sum_mV"],
        n_ceil_flanks=m1_cfg.n_ceil_flanks,
    )
    m2 = compute_scan_summary_metrics(
        res2["stimuli_mA"],
        res2["cmap_neg_peak_mV"],
        res2["cmap_p2p_mV"],
        res2["cmap_area_mV_ms"],
        res2["scalar_sum_mV"],
        n_ceil_flanks=pert2.scan_cfg.n_ceil_flanks,
    )

    pair_metrics = {
        "true_mune": int(pool.n_units),
        "dlog_peak": math.log(max(m2["supramax_neg_peak_mV"], 1e-4) / max(m1["supramax_neg_peak_mV"], 1e-4)),
        "dlog_s50": math.log(max(m2["s50_mA"], 1e-4) / max(m1["s50_mA"], 1e-4)),
        "smup_corr": _safe_pearson_corr(res1["smup_neg_peaks_mV"], res2["smup_neg_peaks_mV"]),
        "thresh_corr": _safe_pearson_corr(res1["thresholds_mA"], res2["thresholds_mA"]),
    }

    return {
        "visit1": res1,
        "visit2": res2,
        "perturbation1": pert1,
        "perturbation": pert2,
        "metrics1": m1,
        "metrics2": m2,
        "pair_metrics": pair_metrics,
    }


def main() -> None:
    """Run a Visit-1 vs Visit-2 physical test-retest CMAP scan pair and export to runs/latest."""
    parser = argparse.ArgumentParser(description="Simulate a physical Visit-1 / Visit-2 CMAP scan retest pair.")
    parser.add_argument("--muscle", type=str, default="APB", help="Muscle preset: APB, ADM, or TA")
    parser.add_argument("--n-units", type=int, default=None, help="Optional motor unit count override")
    parser.add_argument("--n-stim", type=int, default=500, help="Number of ramp stimuli")
    parser.add_argument("--als-loss", type=float, default=0.0, help="Fraction of motor units lost in ALS remodeling")
    parser.add_argument("--ff-vuln", type=float, default=2.5, help="Relative vulnerability of largest FF units")
    parser.add_argument("--sprout-cap", type=float, default=5.5, help="Max collateral sprouting expansion factor")
    parser.add_argument("--clean", action="store_true", help="Disable realistic recording noise/artifacts")
    parser.add_argument("--no-artifact", action="store_true", help="Keep realistic noise/AC filter without artifact")
    parser.add_argument("--fs", type=int, default=10_000, help="Recording sampling rate (Hz)")
    parser.add_argument("--seed", type=int, default=42, help="Visit-1 / anatomy random seed")
    parser.add_argument("--retest-seed", type=int, default=1042, help="Visit-2 physical perturbation seed")
    args = parser.parse_args()

    preset = get_preset(args.muscle)
    pool_cfg = replace(
        preset.pool_cfg,
        n_units=args.n_units if args.n_units is not None else preset.pool_cfg.n_units,
        seed=args.seed,
    )
    nerve_cfg = replace(preset.nerve_cfg, seed=args.seed)
    muscle_cfg = replace(preset.muscle_cfg, seed=args.seed)
    rec_cfg = replace(
        preset.recording_cfg,
        enabled=not args.clean,
        include_stim_artifact=not args.no_artifact,
        seed=args.seed,
    )
    preset = replace(
        preset,
        pool_cfg=pool_cfg,
        nerve_cfg=nerve_cfg,
        muscle_cfg=muscle_cfg,
        recording_cfg=rec_cfg,
    )
    scan_cfg = CMAPScanConfig(n_ramp_stimuli=args.n_stim, seed=args.seed)
    retest_cfg = RetestPerturbationConfig(seed=args.retest_seed)

    device = get_device(prefer_cuda=True)
    dev_info = device_summary(device)

    t0 = time.perf_counter()
    pool = build_pool(pool_cfg, device=device)
    nerve = build_nerve(pool, config=nerve_cfg)
    muscle = build_muscle(pool, nerve, nerve_cfg=nerve_cfg, config=muscle_cfg)

    remodel_stats: dict[str, object] | None = None
    fiber_delay_ms: torch.Tensor | None = None
    fiber_radius_mm: torch.Tensor | None = None
    expansion_ratio: torch.Tensor | None = None
    fiber_reinn_all: torch.Tensor | None = None

    if args.als_loss > 0.0:
        als_cfg = ALSConfig(
            loss_fraction=args.als_loss,
            ff_vulnerability=args.ff_vuln,
            max_expansion_factor=args.sprout_cap,
            seed=args.seed,
        )
        rem = apply_als_remodeling(pool, nerve, muscle, nerve_cfg=nerve_cfg, config=als_cfg)
        pool = rem.pool
        nerve = rem.nerve
        muscle = rem.muscle
        fiber_delay_ms = rem.fiber_delay_ms
        fiber_radius_mm = rem.fiber_radius_mm
        expansion_ratio = rem.expansion_ratio
        fiber_reinn_all = rem.fiber_reinnervated
        remodel_stats = rem.stats

    disp_idx = select_display_fibers(muscle, config=muscle_cfg)
    fiber_geom = torch.stack(
        [
            muscle.x_start_mm[disp_idx],
            muscle.x_end_mm[disp_idx],
            muscle.x_iz_mm[disp_idx],
            muscle.y_mm[disp_idx],
            muscle.z_mm[disp_idx],
            muscle.cv_m_s[disp_idx],
        ],
        dim=1,
    ).contiguous()
    fiber_mu_disp = muscle.fiber_mu[disp_idx].contiguous()
    fiber_reinn_disp = fiber_reinn_all[disp_idx].contiguous() if fiber_reinn_all is not None else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    geom_ms = (time.perf_counter() - t0) * 1000.0

    pair = simulate_retest_pair(
        pool,
        nerve,
        muscle,
        preset,
        fs_hz=args.fs,
        config=scan_cfg,
        recording_cfg=rec_cfg,
        fiber_delay_ms=fiber_delay_ms,
        fiber_radius_mm=fiber_radius_mm,
        expansion_ratio=expansion_ratio,
        retest_cfg=retest_cfg,
    )
    res1 = pair["visit1"]
    res2 = pair["visit2"]
    pert1: RetestPerturbation | None = pair["perturbation1"]
    pert: RetestPerturbation = pair["perturbation"]
    m1: dict[str, float] = pair["metrics1"]
    m2: dict[str, float] = pair["metrics2"]
    pm: dict[str, float | int] = pair["pair_metrics"]

    electrodes1: ElectrodeArray = res1["electrodes"]
    electrodes2: ElectrodeArray = res2["electrodes"]
    cathode1: torch.Tensor = res1["cathode_pos_mm"]
    cathode2: torch.Tensor = res2["cathode_pos_mm"]
    stim1: torch.Tensor = res1["stimuli_mA"]
    time1: torch.Tensor = res1["cmap_time_ms"]

    total_ms = (
        geom_ms
        + float(res1["muap_ms"])
        + float(res1["scan_ms"])
        + float(res2["muap_ms"])
        + float(res2["scan_ms"])
    )
    mode_tag = "Clean" if args.clean else ("Realistic (No Art)" if args.no_artifact else "Realistic Qtrac")
    als_tag = f" | ALS -{int(round(args.als_loss * 100))}%" if remodel_stats is not None else ""

    run_dir = Path("runs") / "latest"
    manifest = {
        "run_name": f"Step 8 — {preset.key} Test–Retest [{mode_tag}{als_tag}] ({pool.n_units} MUs)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fs_hz": args.fs,
        "duration_s": round(float(time1[-1].item() - time1[0].item()) / 1000.0, 4),
        "n_samples": int(time1.numel()),
        "compute_ms": round(total_ms, 2),
        "device": dev_info,
        "cmap_scan": {
            "muscle": preset.key,
            "full_name": preset.full_name,
            "n_stimuli": int(stim1.numel()),
            "n_units": pool.n_units,
            "n_waveform_samples": int(time1.numel()),
            "pre_stim_ms": rec_cfg.pre_stim_ms,
            "artifact_end_ms": scan_cfg.artifact_end_ms,
            "recording_enabled": rec_cfg.enabled,
            "supramax_neg_peak_mV": round(m1["supramax_neg_peak_mV"], 3),
            "supramax_scalar_mV": round(m1["supramax_scalar_mV"], 3),
            "phase_cancel_pct": round(m1["phase_cancel_pct"], 2),
            "s5_mA": round(m1["s5_mA"], 2),
            "s50_mA": round(m1["s50_mA"], 2),
            "s95_mA": round(m1["s95_mA"], 2),
        },
        "retest": {
            "true_mune": pm["true_mune"],
            "v1_g1_offset_xz_mm": [round(v, 2) for v in (pert1.g1_offset_xz_mm if pert1 else (0.0, 0.0))],
            "v2_g1_offset_xz_mm": [round(v, 2) for v in pert.g1_offset_xz_mm],
            "v1_g2_offset_xz_mm": [round(v, 2) for v in (pert1.g2_offset_xz_mm if pert1 else (0.0, 0.0))],
            "v2_g2_offset_xz_mm": [round(v, 2) for v in pert.g2_offset_xz_mm],
            "v1_cathode_offset_xyz_mm": [round(v, 2) for v in (pert1.cathode_offset_xyz_mm if pert1 else (0.0, 0.0, 0.0))],
            "v2_cathode_offset_xyz_mm": [round(v, 2) for v in pert.cathode_offset_xyz_mm],
            "v1_sigma_r_S_m": round(pert1.sigma_r_S_m if pert1 else 0.1, 4),
            "v2_sigma_r_S_m": round(pert.sigma_r_S_m, 4),
            "v1_supramax_mV": round(m1["supramax_neg_peak_mV"], 3),
            "v2_supramax_mV": round(m2["supramax_neg_peak_mV"], 3),
            "v1_s50_mA": round(m1["s50_mA"], 2),
            "v2_s50_mA": round(m2["s50_mA"], 2),
            "peak_shift_pct": round((math.exp(pm["dlog_peak"]) - 1.0) * 100.0, 2),
            "s50_shift_pct": round((math.exp(pm["dlog_s50"]) - 1.0) * 100.0, 2),
            "smup_corr": round(pm["smup_corr"], 4),
            "thresh_corr": round(pm["thresh_corr"], 4),
        },
        "scene3d": {
            "units": "mm",
            "n_units": pool.n_units,
            "n_path_points": nerve_cfg.n_path_points,
            "muscle": {
                "x_start": 0.0,
                "x_end": nerve_cfg.muscle_length_mm,
                "radius": nerve_cfg.muscle_radius_mm,
                "width_ratio": nerve_cfg.muscle_width_ratio,
                "iz_center": nerve_cfg.iz_center_mm,
            },
            "nerve": {
                "trunk_x_start": -nerve_cfg.trunk_length_mm,
                "nmj_delay_ms": nerve_cfg.nmj_delay_ms,
            },
            "fibers": {
                "n_total": muscle.n_fibers,
                "n_display": int(disp_idx.numel()),
                "wave_length_mm": 6.0,
            },
            "electrodes": {
                "n_electrodes": electrodes1.positions_mm.shape[0],
                "skin_y_mm": round(electrodes1.skin_y_mm, 2),
                "radius_mm": electrodes1.electrode_radius_mm,
                "color_scale_uV": round(max(1.0, m1["supramax_neg_peak_mV"] * 1000.0), 1),
            },
            "cathode": {
                "pos_mm": [round(float(v), 2) for v in cathode1.tolist()],
                "v2_pos_mm": [round(float(v), 2) for v in cathode2.tolist()],
                "radius_mm": 3.0,
            },
            "types": [
                {"id": 0, "label": "Type S", "color": "#38bdf8"},
                {"id": 1, "label": "Type FR", "color": "#34d399"},
                {"id": 2, "label": "Type FF", "color": "#f472b6"},
            ],
        },
    }
    if remodel_stats is not None:
        manifest["remodeling"] = remodel_stats

    export_arrays = {
        "stim_mA": stim1,
        "cmap_neg_peak_mV": res1["cmap_neg_peak_mV"],
        "cmap_p2p_mV": res1["cmap_p2p_mV"],
        "cmap_area_mV_ms": res1["cmap_area_mV_ms"],
        "scalar_sum_mV": res1["scalar_sum_mV"],
        "cmap_time_ms": time1,
        "cmap_waveforms_mV": res1["cmap_waveforms_mV"],
        "fired_mask": res1["fired_mask"],
        "unit_thresholds_mA": res1["thresholds_mA"],
        "axon_paths": nerve.axon_paths_mm,
        "unit_type": pool.unit_type,
        "fiber_geom": fiber_geom,
        "fiber_mu": fiber_mu_disp,
        "mu_fiber_count": muscle.mu_fiber_count,
        "electrode_pos": electrodes1.positions_mm,
        "v2_stim_mA": res2["stimuli_mA"],
        "v2_cmap_neg_peak_mV": res2["cmap_neg_peak_mV"],
        "v2_cmap_p2p_mV": res2["cmap_p2p_mV"],
        "v2_scalar_sum_mV": res2["scalar_sum_mV"],
        "v2_cmap_time_ms": res2["cmap_time_ms"],
        "v2_cmap_waveforms_mV": res2["cmap_waveforms_mV"],
        "v2_fired_mask": res2["fired_mask"],
        "v2_electrode_pos": electrodes2.positions_mm,
    }
    if fiber_reinn_disp is not None:
        export_arrays["fiber_reinnervated"] = fiber_reinn_disp

    out_path = save_run(run_dir, manifest, export_arrays)

    gpu_label = dev_info.get("gpu_name", dev_info["device"])
    print(f"Muscle: {preset.full_name} [{preset.key}] ({mode_tag}{als_tag}) | Device: {gpu_label} ({dev_info['device']})")
    print(f"True MUNE (fixed across visits): {pm['true_mune']} MUs | Fibers: {muscle.n_fibers:,}")
    if pert1 is not None:
        print(
            f"Physical Visit-1 Offsets:      "
            f"G1=({pert1.g1_offset_xz_mm[0]:+.2f}, {pert1.g1_offset_xz_mm[1]:+.2f}) mm | "
            f"Cathode=({pert1.cathode_offset_xyz_mm[0]:+.2f}, {pert1.cathode_offset_xyz_mm[1]:+.2f}, {pert1.cathode_offset_xyz_mm[2]:+.2f}) mm | "
            f"sigma_r={pert1.sigma_r_S_m:.3f} S/m"
        )
    print(
        f"Physical Visit-2 Offsets:      "
        f"G1=({pert.g1_offset_xz_mm[0]:+.2f}, {pert.g1_offset_xz_mm[1]:+.2f}) mm | "
        f"Cathode=({pert.cathode_offset_xyz_mm[0]:+.2f}, {pert.cathode_offset_xyz_mm[1]:+.2f}, {pert.cathode_offset_xyz_mm[2]:+.2f}) mm | "
        f"sigma_r={pert.sigma_r_S_m:.3f} S/m"
    )
    print(
        f"Visit 1: CMAP={m1['supramax_neg_peak_mV']:.2f} mV | S50={m1['s50_mA']:.2f} mA | "
        f"Cancel={m1['phase_cancel_pct']:.1f}% | (muap={res1['muap_ms']:.1f}ms, scan={res1['scan_ms']:.1f}ms)"
    )
    print(
        f"Visit 2: CMAP={m2['supramax_neg_peak_mV']:.2f} mV | S50={m2['s50_mA']:.2f} mA | "
        f"Cancel={m2['phase_cancel_pct']:.1f}% | (muap={res2['muap_ms']:.1f}ms, scan={res2['scan_ms']:.1f}ms)"
    )
    print(
        f"Pair Summary: Peak shift={(math.exp(pm['dlog_peak']) - 1.0) * 100.0:+.1f}% | "
        f"S50 shift={(math.exp(pm['dlog_s50']) - 1.0) * 100.0:+.1f}% | "
        f"SMUP r={pm['smup_corr']:.4f} | Thresh r={pm['thresh_corr']:.4f} | Total={total_ms:.1f} ms"
    )
    print(f"Saved Visit-1/Visit-2 overlay run to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
