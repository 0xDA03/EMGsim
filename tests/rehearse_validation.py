"""Rehearse sim.validate on simulated scans only: good copies should pass, broken ones should fail.

Run from the project folder: uv run python -m tests.rehearse_validation
"""

from __future__ import annotations

import argparse
import contextlib
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import sys

import numpy as np

import sim.batch as batch
from sim import validate

HERE = Path("runs/validation_rehearsal")
N_PAIRS, N_SINGLE, N_ALS = 146, 200, 200  # same numbers as the real dataset

_sample = batch.sample_subject_config
_retest = batch.RetestPerturbationConfig


def _edit(preset=None, scan=None, muscle=None, recording=None):
    """Wrap the subject sampler so that chosen settings are changed after sampling."""

    def wrapped(*a, **k):
        p, als, c1, c2 = _sample(*a, **k)
        if preset:
            p = replace(p, **preset(p))
        if muscle:
            p = replace(p, muscle_cfg=replace(p.muscle_cfg, **muscle(p.muscle_cfg)))
        if recording:
            p = replace(p, recording_cfg=replace(p.recording_cfg, **recording(p.recording_cfg)))
        if scan:
            c1, c2 = replace(c1, **scan(c1)), replace(c2, **scan(c2))
        return p, als, c1, c2

    return wrapped


BREAKS = {
    "good copy A": {},
    "good copy B": {},
    "good copy C": {},
    "axons flicker 2.5x too much": {"sampler": _edit(scan=lambda c: {"rel_spread_mean": 2.5 * c.rel_spread_mean})},
    "climb much too wide": {
        "sampler": _edit(scan=lambda c: {"dist_exponent": 2.5 * c.dist_exponent, "nodal_scatter_cv": 0.2})
    },
    "3x too much wobble at the top": {
        "sampler": _edit(recording=lambda r: {"evoked_noise_uV": 3.0 * r.evoked_noise_uV})
    },
    "all motor units the same size": {
        "sampler": _edit(
            muscle=lambda m: {
                "min_fibers_per_mu": (m.min_fibers_per_mu + m.max_fibers_per_mu) // 2,
                "max_fibers_per_mu": (m.min_fibers_per_mu + m.max_fibers_per_mu) // 2 + 1,
            }
        )
    },
    "visits 3x too alike": {
        "retest": lambda **k: replace(
            _retest(**k),
            g1_dx_frac_len=0.02,
            g1_dz_frac_rad=0.08,
            sigma_r_log_sd=0.04,
            thresh_scale_log_sd=0.045,
            cathode_dx_mm=1.2,
            cathode_dy_mm=0.2,
            cathode_dz_mm=0.45,
        )
    },
}


def make_batch(name: str, seed: int, n_hc: int, n_als: int, sampler=None, retest=None) -> list[Path]:
    """Generate healthy and unit-loss batches, reusing files that already exist."""
    batch.sample_subject_config = sampler or _sample
    batch.RetestPerturbationConfig = retest or _retest
    paths = []
    try:
        for kind, n, lo, hi in (("hc", n_hc, 100, 250), ("als", n_als, 5, 80)):
            path = HERE / f"{name.replace(' ', '_')}_{kind}.npz"
            if not path.exists():
                with contextlib.redirect_stdout(io.StringIO()):
                    batch.generate_batch(n, ["APB"], mune_min=lo, mune_max=hi, seed=seed, out_path=path)
            paths.append(path)
    finally:
        batch.sample_subject_config = _sample
        batch.RetestPerturbationConfig = _retest
    return paths


def write_pretend_real(paths: list[Path], out: Path) -> None:
    """Write simulated scans in the real-data CSV layout, highest stimulus first."""
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "group", "visit", "stim_mA", "amp_mV"])
        for path, group, wanted in zip(paths, ("HC", "ALS"), (N_PAIRS + N_SINGLE, N_ALS)):
            with np.load(path) as z:
                d = {k: z[k] for k in z.files}
            keep = np.flatnonzero((d["loss_fraction"] > 0) == (group == "ALS"))[:wanted]
            if len(keep) < wanted:
                raise SystemExit(f"{path.name}: only {len(keep)} {group} people, need {wanted}")
            for r, i in enumerate(keep):
                for v in (1, 2) if group == "HC" and r < N_PAIRS else (1,):
                    n = int(d[f"v{v}_len"][i])
                    for x, y in zip(d[f"v{v}_stim_mA"][i, :n][::-1], d[f"v{v}_resp_mV"][i, :n][::-1]):
                        w.writerow([f"{group}{r}", group, v, f"{x:.4f}", f"{y:.5f}"])


def main() -> None:
    """Run the full command-line path on each good or broken copy and list what was flagged."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=int, default=1200, help="Simulated people per group in the comparison pool")
    ap.add_argument("--only", nargs="+", default=None, help="Run only copies whose name contains one of these words")
    args = ap.parse_args()
    HERE.mkdir(parents=True, exist_ok=True)
    pool = make_batch("pool", 11, args.pool, args.pool)
    for k, (name, brk) in enumerate(BREAKS.items()):
        if args.only and not any(word in name for word in args.only):
            continue
        paths = make_batch(name, 100 + k, 440, N_ALS + 30, brk.get("sampler"), brk.get("retest"))
        folder = HERE / name.replace(" ", "_")
        folder.mkdir(exist_ok=True)
        write_pretend_real(paths, folder / "scans.csv")
        for half in ([], ["--final"]):
            sys.argv = ["validate", "--real", str(folder / "scans.csv"), "--sim", *map(str, pool), *half]
            with contextlib.redirect_stdout(io.StringIO()):
                validate.main()
            res = json.loads((folder / f"validation_{'locked' if half else 'tuning'}.json").read_text())
            flags, unclear = [], 0
            blocks = [("healthy", res["HC"]["population"]), ("healthy matched", res["HC"]["matched"]),
                      ("ALS matched", res["ALS"]["matched"]), ("retest", res["retest"]["features"])]
            for label, block in blocks:
                flags += [f"{label}: {f}" for f, c in block.items() if c["verdict"] == "fail"]
                unclear += sum(c["verdict"] == "unclear" for c in block.values())
            spots = [res["HC"]["population_spot"], res["HC"]["matched_spot"], res["ALS"]["matched_spot"]]
            print(f"\n{name} [{'locked' if half else 'tuning'} half]")
            print("  picks the fake: " + ", ".join(f"{100 * s['picks_fake']:.0f}% ({s['verdict']})" for s in spots))
            print(f"  look-alikes: HC {res['HC']['coverage']['share']:.2f}, ALS {res['ALS']['coverage']['share']:.2f}")
            print(f"  unclear: {unclear} | flagged: {'; '.join(flags) or 'nothing'}", flush=True)


if __name__ == "__main__":
    main()
