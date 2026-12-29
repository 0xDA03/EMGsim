"""Anatomical and physiological presets for APB, ADM, and TA muscles."""

from __future__ import annotations

from dataclasses import dataclass

from .muscle import MuscleConfig
from .nerve import NerveConfig
from .pool import PoolConfig
from .recording import RecordingConfig


@dataclass(frozen=True)
class MusclePreset:
    """Complete anatomical, nerve, muscle fiber, electrode, and recording preset."""

    key: str
    full_name: str
    pool_cfg: PoolConfig
    nerve_cfg: NerveConfig
    muscle_cfg: MuscleConfig
    recording_cfg: RecordingConfig
    fat_thickness_mm: float
    skin_thickness_mm: float
    g1_x_mm: float
    g2_x_mm: float
    elec_radius_mm: float
    stim_x_mm: float
    cathode_depth_mm: float
    base_threshold_mA: float
    terminal_delay_ms: float
    muap_duration_ms: float
    diam_exponent: float = 0.50
    dist_exponent: float = 0.58
    sigma_r_S_m: float = 0.1
    nodal_scatter_cv: float = 0.08
    nodal_tail: float = 0.0
    nodal_clip: float = 1.2
    sprout_flicker_boost: float = 0.35  # extra threshold flicker of units enlarged by sprouting


MUSCLE_PRESETS: dict[str, MusclePreset] = {
    "APB": MusclePreset(
        key="APB",
        full_name="Abductor Pollicis Brevis (Median nerve)",
        pool_cfg=PoolConfig(n_units=145),
        nerve_cfg=NerveConfig(
            trunk_length_mm=70.0,
            muscle_length_mm=50.0,
            # The electrode picks up the whole median-nerve thenar group: a flat slab, not a round belly, whose
            # endplates are spread along the fibers. Both are needed for a re-placed electrode to change the
            # number of units it effectively sees, as real retest pairs show (December 2026).
            muscle_radius_mm=5.0,
            muscle_width_ratio=3.0,
            iz_center_mm=25.0,
            iz_spread_mm=8.0,
            trunk_radius_mm=1.45,
            diameter_min_um=8.0,
            diameter_max_um=11.5,
            nmj_delay_ms=1.0,
        ),
        muscle_cfg=MuscleConfig(
            min_fibers_per_mu=50,
            max_fibers_per_mu=430,
            territory_radius_min_mm=1.8,
            territory_radius_max_mm=4.2,
            tendon_jitter_mm=1.5,
            endplate_scatter_mm=2.5,
        ),
        recording_cfg=RecordingConfig(
            elec_smooth_sigma_ms=0.20,
            hp_cutoff_hz=6.0,
            artifact_peak_mV_per_mA=0.65,
            artifact_tail_mV_per_mA=0.0025,
            # Noise tuned to the pulse-to-pulse scatter of real APB scans (tuning half, December 2026).
            drift_rms_uV=4.0,
            hum60_rms_uV=1.1,
            hf_tone_rms_uV=0.4,
            white_rms_uV=0.95,
            bg_emg_prob=0.05,
            twitch_jitter_rel=0.0,
            evoked_noise_uV=21.0,
        ),
        fat_thickness_mm=1.5,
        skin_thickness_mm=1.0,
        g1_x_mm=25.0,
        g2_x_mm=65.0,
        elec_radius_mm=5.0,
        stim_x_mm=-55.0,
        cathode_depth_mm=4.5,
        base_threshold_mA=9.5,
        terminal_delay_ms=1.6,
        muap_duration_ms=25.0,
        diam_exponent=-0.60,  # negative: in real APB scans the units recruited last are the larger ones
        dist_exponent=0.70,
        nodal_scatter_cv=0.13,
        nodal_tail=1.0,
        nodal_clip=0.6,
        sprout_flicker_boost=0.0,  # real ALS scans show no extra flicker
    ),
    "ADM": MusclePreset(
        key="ADM",
        full_name="Abductor Digiti Minimi (Ulnar nerve)",
        pool_cfg=PoolConfig(n_units=160),
        nerve_cfg=NerveConfig(
            trunk_length_mm=72.0,
            muscle_length_mm=55.0,
            muscle_radius_mm=8.5,
            iz_center_mm=27.5,
            iz_spread_mm=2.5,
            trunk_radius_mm=2.2,
            diameter_min_um=8.0,
            diameter_max_um=11.5,
            nmj_delay_ms=1.0,
        ),
        muscle_cfg=MuscleConfig(
            min_fibers_per_mu=55,
            max_fibers_per_mu=220,
            territory_radius_min_mm=2.2,
            territory_radius_max_mm=6.0,
            tendon_jitter_mm=1.5,
            endplate_scatter_mm=1.5,
        ),
        recording_cfg=RecordingConfig(
            elec_smooth_sigma_ms=0.20,
            hp_cutoff_hz=6.0,
            artifact_peak_mV_per_mA=0.65,
            artifact_tail_mV_per_mA=0.007,
            drift_rms_uV=8.0,
            hum60_rms_uV=2.0,
            white_rms_uV=2.5,
            bg_emg_prob=0.08,
            twitch_jitter_rel=0.0040,
        ),
        fat_thickness_mm=1.5,
        skin_thickness_mm=1.0,
        g1_x_mm=27.5,
        g2_x_mm=70.0,
        elec_radius_mm=5.0,
        stim_x_mm=-55.0,
        cathode_depth_mm=5.0,
        base_threshold_mA=9.0,
        terminal_delay_ms=1.6,
        muap_duration_ms=25.0,
        diam_exponent=0.50,
        dist_exponent=0.58,
    ),
    "TA": MusclePreset(
        key="TA",
        full_name="Tibialis Anterior (Common fibular nerve)",
        pool_cfg=PoolConfig(n_units=150),
        nerve_cfg=NerveConfig(
            trunk_length_mm=100.0,
            muscle_length_mm=200.0,
            muscle_radius_mm=17.0,
            iz_center_mm=70.0,
            iz_spread_mm=6.0,
            trunk_radius_mm=3.5,
            diameter_min_um=6.8,
            diameter_max_um=9.8,
            nmj_delay_ms=1.0,
        ),
        muscle_cfg=MuscleConfig(
            min_fibers_per_mu=250,
            max_fibers_per_mu=1200,
            territory_radius_min_mm=4.5,
            territory_radius_max_mm=12.0,
            tendon_jitter_mm=5.0,
            endplate_scatter_mm=3.5,
        ),
        recording_cfg=RecordingConfig(
            elec_smooth_sigma_ms=0.65,
            hp_cutoff_hz=5.0,
            artifact_peak_mV_per_mA=1.20,
            artifact_tail_mV_per_mA=0.035,
            drift_rms_uV=35.0,
            hum60_rms_uV=5.0,
            white_rms_uV=6.0,
            bg_emg_prob=0.40,
            twitch_jitter_rel=0.0055,
        ),
        fat_thickness_mm=3.0,
        skin_thickness_mm=1.5,
        g1_x_mm=70.0,
        g2_x_mm=225.0,
        elec_radius_mm=6.0,
        stim_x_mm=-85.0,
        cathode_depth_mm=8.0,
        base_threshold_mA=14.0,
        terminal_delay_ms=1.2,
        muap_duration_ms=45.0,
        diam_exponent=0.55,
        dist_exponent=1.00,
    ),
}


def get_preset(name: str) -> MusclePreset:
    """Return a MusclePreset by case-insensitive key (APB, ADM, or TA)."""
    key = name.strip().upper()
    if key not in MUSCLE_PRESETS:
        available = ", ".join(sorted(MUSCLE_PRESETS))
        raise ValueError(f"Unknown muscle preset '{name}'. Available presets: {available}")
    return MUSCLE_PRESETS[key]
