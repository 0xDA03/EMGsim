"""ALS motor unit loss and 3D spatial collateral sprouting (neuromuscular remodeling)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .muscle import MuscleFibers
from .nerve import MotorNerve, NerveConfig
from .pool import MotorUnitPool, UNIT_TYPE_LABELS


@dataclass(frozen=True)
class ALSConfig:
    """Parameters governing selective motor unit loss and collateral sprouting."""

    loss_fraction: float = 0.0
    ff_vulnerability: float = 2.5
    sprouting_radius_mm: float | None = None
    max_expansion_factor: float = 5.5
    sprouting_heterogeneity_cv: float = 0.70
    sprout_cv_m_s: float = 1.2
    native_delay_jitter_ms: float = 0.15
    hypertrophy_scale: float = 1.08
    reinnervated_radius_scale: float = 0.88
    reinnervated_rs_boost: float = 0.35
    seed: int = 42


@dataclass(frozen=True)
class RemodelingResult:
    """Remodeled motor unit pool, surviving axons, and reinnervated 3D muscle fibers."""

    pool: MotorUnitPool
    nerve: MotorNerve
    muscle: MuscleFibers
    fiber_delay_ms: torch.Tensor
    fiber_radius_mm: torch.Tensor
    fiber_reinnervated: torch.Tensor
    expansion_ratio: torch.Tensor
    stats: dict[str, object]


def _base_fiber_radius_mm(cv_m_s: torch.Tensor) -> torch.Tensor:
    """Default physiological muscle fiber radius (mm) from conduction velocity."""
    return torch.clamp(0.015 + 0.0035 * cv_m_s, min=0.018, max=0.040)


def apply_als_remodeling(
    pool: MotorUnitPool,
    nerve: MotorNerve,
    muscle: MuscleFibers,
    nerve_cfg: NerveConfig = NerveConfig(),
    config: ALSConfig = ALSConfig(),
) -> RemodelingResult:
    """Simulate selective motor neuron loss and 3D collateral sprouting on GPU."""
    device = pool.area_cm2.device
    n_orig = pool.n_units
    f_orig = muscle.n_fibers
    gen = torch.Generator(device=device)
    gen.manual_seed(config.seed + 800)

    base_radius = _base_fiber_radius_mm(muscle.cv_m_s)

    if config.loss_fraction <= 0.0 or n_orig <= 1:
        fiber_delay_ms = torch.abs(
            torch.randn(f_orig, generator=gen, device=device, dtype=torch.float32)
        ) * config.native_delay_jitter_ms
        fiber_reinnervated = torch.zeros(f_orig, device=device, dtype=torch.int32)
        expansion_ratio = torch.ones(n_orig, device=device, dtype=torch.float32)
        surv_by_type = {
            label: int((pool.unit_type == tid).sum().item())
            for tid, label in UNIT_TYPE_LABELS.items()
        }
        return RemodelingResult(
            pool=pool,
            nerve=nerve,
            muscle=muscle,
            fiber_delay_ms=fiber_delay_ms,
            fiber_radius_mm=base_radius,
            fiber_reinnervated=fiber_reinnervated,
            expansion_ratio=expansion_ratio,
            stats={
                "orig_units": n_orig,
                "surviving_units": n_orig,
                "surviving_by_type": surv_by_type,
                "orig_fibers": f_orig,
                "surviving_fibers": f_orig,
                "native_fibers": f_orig,
                "reinnervated_fibers": 0,
                "atrophied_fibers": 0,
                "reinnervation_pct": 0.0,
                "mean_expansion": 1.0,
                "max_expansion": 1.0,
                "mean_sprout_delay_ms": 0.0,
            },
        )

    # 1. Weighted motor unit death (Type FF preferentially vulnerable when ff_vulnerability > 1).
    loss_clamped = min(0.996, max(0.0, float(config.loss_fraction)))
    n_surv = max(1, int(round(n_orig * (1.0 - loss_clamped))))
    n_dead = n_orig - n_surv

    u_size = torch.linspace(0.0, 1.0, n_orig, device=device, dtype=torch.float32)
    death_weights = 1.0 + (config.ff_vulnerability - 1.0) * u_size
    u_rand = torch.clamp(torch.rand(n_orig, generator=gen, device=device, dtype=torch.float32), min=1e-7, max=1.0 - 1e-7)
    gumbel_keys = torch.log(death_weights) - torch.log(-torch.log(u_rand))
    _, order = torch.sort(gumbel_keys, descending=True)
    dead_mask = torch.zeros(n_orig, device=device, dtype=torch.bool)
    dead_mask[order[:n_dead]] = True

    surv_idx = (~dead_mask).nonzero(as_tuple=False).flatten()
    surv_idx, _ = torch.sort(surv_idx)

    # Remap old unit id -> new surviving unit id [0..n_surv-1], or -1 for dead units.
    old_to_new = torch.full((n_orig,), -1, device=device, dtype=torch.int64)
    old_to_new[surv_idx] = torch.arange(n_surv, device=device, dtype=torch.int64)

    new_pool = MotorUnitPool(
        n_units=n_surv,
        area_cm2=pool.area_cm2[surv_idx].contiguous(),
        g_Ks=pool.g_Ks[surv_idx].contiguous(),
        tau_ahp_ms=pool.tau_ahp_ms[surv_idx].contiguous(),
        unit_type=pool.unit_type[surv_idx].contiguous(),
    )
    new_nerve = MotorNerve(
        axon_paths_mm=nerve.axon_paths_mm[surv_idx].contiguous(),
        axon_length_mm=nerve.axon_length_mm[surv_idx].contiguous(),
        axon_diameter_um=nerve.axon_diameter_um[surv_idx].contiguous(),
        conduction_vel_m_s=nerve.conduction_vel_m_s[surv_idx].contiguous(),
        conduction_delay_ms=nerve.conduction_delay_ms[surv_idx].contiguous(),
        fascicle_id=nerve.fascicle_id[surv_idx].contiguous(),
        nmj_pos_mm=nerve.nmj_pos_mm[surv_idx].contiguous(),
    )

    # 2. Partition original fibers into surviving native vs orphaned fibers.
    orig_fiber_new_mu = old_to_new[muscle.fiber_mu.to(torch.int64)]
    native_mask = orig_fiber_new_mu >= 0
    orphan_mask = ~native_mask

    native_idx = native_mask.nonzero(as_tuple=False).flatten()
    orphan_idx = orphan_mask.nonzero(as_tuple=False).flatten()

    orig_surv_counts = muscle.mu_fiber_count[surv_idx].to(torch.int64)
    surv_terr_r = muscle.mu_territory_radius_mm[surv_idx]
    if config.sprouting_heterogeneity_cv > 0.0 and n_surv > 1:
        sprout_vigor = torch.exp(
            torch.randn(n_surv, generator=gen, device=device, dtype=torch.float32) * config.sprouting_heterogeneity_cv
        )
        sprout_vigor = torch.clamp(sprout_vigor / torch.clamp(torch.median(sprout_vigor), min=1e-4), min=0.20, max=3.50)
    else:
        sprout_vigor = torch.ones(n_surv, device=device, dtype=torch.float32)
    unit_exp_cap = 1.0 + max(0.0, config.max_expansion_factor - 1.0) * torch.clamp(sprout_vigor, max=2.50)
    max_cap = torch.round(orig_surv_counts.to(torch.float32) * unit_exp_cap).to(torch.int64)
    rem_cap = torch.clamp(max_cap - orig_surv_counts, min=0)

    # 3. Multi-round 3D spatial collateral sprouting of orphaned fibers onto surviving MUs.
    sprout_rad_mm = (
        float(config.sprouting_radius_mm)
        if config.sprouting_radius_mm is not None
        else 0.55 * nerve_cfg.muscle_radius_mm
    )
    n_orphans = int(orphan_idx.numel())
    adopted_mu = torch.full((n_orphans,), -1, device=device, dtype=torch.int64)
    adopted_dist = torch.zeros((n_orphans,), device=device, dtype=torch.float32)

    if n_orphans > 0 and int(rem_cap.sum().item()) > 0:
        orp_y = muscle.y_mm[orphan_idx].unsqueeze(1)
        orp_z = muscle.z_mm[orphan_idx].unsqueeze(1)
        mu_y = new_nerve.nmj_pos_mm[:, 1].unsqueeze(0)
        mu_z = new_nerve.nmj_pos_mm[:, 2].unsqueeze(0)
        dist_mat = torch.hypot(orp_y - mu_y, orp_z - mu_z)  # (F_orphan, N_surv)

        reach = (surv_terr_r + sprout_rad_mm).unsqueeze(0)
        dist_mat = torch.where(dist_mat <= reach, dist_mat, torch.full_like(dist_mat, float("inf")))
        # Vigorous surviving units outcompete metabolically stressed neighbors within anatomical reach.
        eff_dist_mat = dist_mat / torch.pow(sprout_vigor.unsqueeze(0), 0.85)

        unassigned = torch.ones(n_orphans, device=device, dtype=torch.bool)
        for _ in range(10):
            if not unassigned.any() or int(rem_cap.sum().item()) == 0:
                break
            avail_cols = rem_cap > 0
            cand_dist = torch.where(avail_cols.unsqueeze(0), eff_dist_mat, torch.full_like(eff_dist_mat, float("inf")))
            min_eff_d, best_s = cand_dist.min(dim=1)
            eligible = unassigned & torch.isfinite(min_eff_d)
            if not eligible.any():
                break

            elig_idx = eligible.nonzero(as_tuple=False).flatten()
            elig_s = best_s[elig_idx]
            elig_eff_d = min_eff_d[elig_idx]
            elig_d = dist_mat[elig_idx, elig_s]

            # Sort candidates by (target_mu, effective_distance) so each unit greedily adopts its closest orphans.
            sort_key = elig_s.to(torch.float64) * 1e6 + elig_eff_d.to(torch.float64)
            order_c = torch.argsort(sort_key)
            elig_idx = elig_idx[order_c]
            elig_s = elig_s[order_c]
            elig_d = elig_d[order_c]

            counts_s = torch.bincount(elig_s, minlength=n_surv)
            offsets = torch.zeros(n_surv, device=device, dtype=torch.int64)
            if n_surv > 1:
                offsets[1:] = torch.cumsum(counts_s[:-1], dim=0)
            local_rank = torch.arange(elig_s.numel(), device=device, dtype=torch.int64) - offsets[elig_s]
            accept = local_rank < rem_cap[elig_s]
            if not accept.any():
                break

            acc_orphans = elig_idx[accept]
            acc_s = elig_s[accept]
            acc_d = elig_d[accept]
            adopted_mu[acc_orphans] = acc_s
            adopted_dist[acc_orphans] = acc_d
            unassigned[acc_orphans] = False
            rem_cap = rem_cap - torch.bincount(acc_s, minlength=n_surv)

    adopted_mask = adopted_mu >= 0
    adopted_global_idx = orphan_idx[adopted_mask]
    adopted_new_mu = adopted_mu[adopted_mask]
    adopted_d_mm = adopted_dist[adopted_mask]
    n_native = int(native_idx.numel())
    n_reinn = int(adopted_global_idx.numel())
    n_atrophied = n_orphans - n_reinn

    # 4. Assemble surviving + adopted fibers sorted by new MU index [0..n_surv-1].
    keep_idx = torch.cat([native_idx, adopted_global_idx], dim=0)
    keep_new_mu = torch.cat([orig_fiber_new_mu[native_idx], adopted_new_mu], dim=0)

    native_delays = torch.abs(
        torch.randn(n_native, generator=gen, device=device, dtype=torch.float32)
    ) * config.native_delay_jitter_ms
    sprout_dist = torch.clamp(adopted_d_mm - 0.5 * surv_terr_r[adopted_new_mu], min=0.5)
    sprout_delays = torch.clamp(sprout_dist / max(0.2, config.sprout_cv_m_s), min=0.4, max=5.5)
    keep_delays = torch.cat([native_delays, sprout_delays], dim=0)

    native_radii = base_radius[native_idx] * (1.0 + (config.hypertrophy_scale - 1.0) * loss_clamped)
    reinn_radii = base_radius[adopted_global_idx] * config.reinnervated_radius_scale
    keep_radii = torch.cat([native_radii, reinn_radii], dim=0)

    keep_reinn = torch.cat(
        [
            torch.zeros(n_native, device=device, dtype=torch.int32),
            torch.ones(n_reinn, device=device, dtype=torch.int32),
        ],
        dim=0,
    )

    sort_mu_order = torch.argsort(keep_new_mu, stable=True)
    keep_idx = keep_idx[sort_mu_order]
    keep_new_mu = keep_new_mu[sort_mu_order]
    keep_delays = keep_delays[sort_mu_order]
    keep_radii = keep_radii[sort_mu_order]
    keep_reinn = keep_reinn[sort_mu_order]

    new_mu_counts = torch.bincount(keep_new_mu, minlength=n_surv).to(torch.int32)
    expansion_ratio = new_mu_counts.to(torch.float32) / torch.clamp(orig_surv_counts.to(torch.float32), min=1.0)

    new_muscle = MuscleFibers(
        n_fibers=int(keep_idx.numel()),
        mu_fiber_count=new_mu_counts,
        mu_territory_radius_mm=surv_terr_r.contiguous(),
        fiber_mu=keep_new_mu.to(torch.int32).contiguous(),
        x_start_mm=muscle.x_start_mm[keep_idx].contiguous(),
        x_end_mm=muscle.x_end_mm[keep_idx].contiguous(),
        x_iz_mm=muscle.x_iz_mm[keep_idx].contiguous(),
        y_mm=muscle.y_mm[keep_idx].contiguous(),
        z_mm=muscle.z_mm[keep_idx].contiguous(),
        cv_m_s=muscle.cv_m_s[keep_idx].contiguous(),
    )

    surv_by_type = {
        label: int((new_pool.unit_type == tid).sum().item())
        for tid, label in UNIT_TYPE_LABELS.items()
    }
    mean_sprout_delay = float(sprout_delays.mean().item()) if n_reinn > 0 else 0.0
    reinn_pct = (100.0 * n_reinn / max(1, new_muscle.n_fibers))

    return RemodelingResult(
        pool=new_pool,
        nerve=new_nerve,
        muscle=new_muscle,
        fiber_delay_ms=keep_delays.contiguous(),
        fiber_radius_mm=keep_radii.contiguous(),
        fiber_reinnervated=keep_reinn.contiguous(),
        expansion_ratio=expansion_ratio.contiguous(),
        stats={
            "orig_units": n_orig,
            "surviving_units": n_surv,
            "surviving_by_type": surv_by_type,
            "orig_fibers": f_orig,
            "surviving_fibers": new_muscle.n_fibers,
            "native_fibers": n_native,
            "reinnervated_fibers": n_reinn,
            "atrophied_fibers": n_atrophied,
            "reinnervation_pct": round(reinn_pct, 1),
            "mean_expansion": round(float(expansion_ratio.mean().item()), 2),
            "max_expansion": round(float(expansion_ratio.max().item()), 2),
            "mean_sprout_delay_ms": round(mean_sprout_delay, 2),
        },
    )
