"""Compare simulated CMAP scans with real ones using only stimulus and negative-peak amplitude.

Real scans come from either a folder of stripped .MEM files or one CSV with one line per stimulus:

    subject,group,visit,stim_mA,amp_mV

group is HC or ALS; visit is 1 or 2 (use 1 for people scanned once). In a folder, the group comes from
the subfolder name, and pairNNNN_test / pairNNNN_retest files are visits 1 and 2 of one person.
Simulated scans come from sim.batch .npz files. The terminal shows verdicts only unless asked for more;
group-level numbers go to a report file. No per-person value is written anywhere.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .batch import MUSCLE_ID_MAP

SPLIT_SALT = "emgsim-validation-v1"
MIN_PEOPLE = 20
N_END = 15  # points used at the bottom and at the top of a scan
N_CLIMB = 120  # climb points kept per scan, so scans with different step sizes stay comparable
N_BOOT = 1000
N_DRAWS = 5  # simulated groups drawn per classifier test, because a single draw can swing by 10 points

# Pass marks, fixed before any real scan is compared.
SHIFT_LIMIT = 0.10  # chance that a simulated value exceeds a real one must stay within 0.5 +/- this
SPREAD_LIMIT = 1.5  # person-to-person spread must agree within this factor
SPOT_LIMIT = 0.65  # a classifier may pick out the fake at most this often (0.5 = coin flip)
COVER_LIMIT = 0.95  # share of real scans that must have a simulated look-alike
MATCH_CALIPER = 0.30  # look-alike distance in real person-to-person SDs

FEATURES: dict[str, str] = {
    "height_mV": "Height of the full response",
    "s50_mA": "Stimulus at half height",
    "width": "Width of the climb, relative to its midpoint",
    "core": "Share of the climb packed into its middle half",
    "lean": "Lean of the climb (early or late)",
    "d50": f"Smoothness (D50 on {N_CLIMB} pulses)",
    "big_step_pct": "Biggest single jump",
    "flicker_pct": "Flicker during the climb",
    "backward": "Share of movement going backwards",
    "foot_noise_uV": "Noise before anything fires",
    "top_noise_pct": "Wobble at full response",
}
SIGNED = {"lean"}  # can be negative, so never log-transformed
MATCH_ON = ("height_mV", "d50")
RETEST = ("height_mV", "s50_mA", "width", "d50")


@dataclass(frozen=True)
class Scan:
    """One measured scan."""

    subject: str
    group: str
    visit: int
    values: dict[str, float]


def isotonic(y: np.ndarray) -> np.ndarray:
    """Return the best-fitting curve that never goes down (pool-adjacent-violators)."""
    vals: list[float] = []
    wts: list[int] = []
    for v in y:
        vals.append(float(v))
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            wts[-2] = w
            vals.pop()
            wts.pop()
    return np.repeat(vals, wts)


def measure_scan(stim_mA: np.ndarray, amp_mV: np.ndarray) -> dict[str, float] | None:
    """Measure one scan. Uses nothing the simulator knows and a real recording would not show."""
    ok = np.isfinite(stim_mA) & np.isfinite(amp_mV) & (stim_mA > 0)
    order = np.argsort(stim_mA[ok], kind="stable")
    x, y = stim_mA[ok][order].astype(float), amp_mV[ok][order].astype(float)
    if x.size < 4 * N_END:
        return None
    foot, top = float(np.median(y[:N_END])), float(np.median(y[-N_END:]))
    rise = top - foot
    if rise < 0.05:
        return None

    frac = (isotonic(y) - foot) / rise
    s5, s25, s50, s75, s95 = (float(x[int(np.argmax(frac >= f))]) for f in (0.05, 0.25, 0.50, 0.75, 0.95))
    if not s5 < s50 < s95:
        return None

    lo = int(np.argmax(frac >= 0.02))
    hi = int(np.argmax(frac >= 0.98)) if frac[-1] >= 0.98 else x.size - 1  # noisy tops may settle just under
    lx = np.log(x)
    targets = np.linspace(lx[lo], lx[hi], N_CLIMB)
    climb = y[np.unique(np.clip(np.searchsorted(lx, targets), lo, hi))]
    if climb.size < 5:
        return None
    jumps = np.sort(np.diff(np.sort(climb)))[::-1]
    d50 = int(np.searchsorted(np.cumsum(jumps), 0.5 * jumps.sum())) + 1
    moves = np.diff(climb)

    def _pulse_sd(v: np.ndarray) -> float:
        return float(np.std(np.diff(v), ddof=1) / np.sqrt(2.0))

    return {
        "height_mV": top,
        "s50_mA": s50,
        "width": (s95 - s5) / s50,
        "core": (s75 - s25) / (s95 - s5),
        "lean": float(np.log((s95 - s50) / (s50 - s5))),
        "d50": float(d50),
        "big_step_pct": 100.0 * float(jumps[0]) / rise,
        "flicker_pct": 100.0 * float(np.sqrt(np.mean((climb - isotonic(climb)) ** 2))) / rise,
        "backward": float(-moves[moves < 0].sum() / max(np.abs(moves).sum(), 1e-9)),
        "foot_noise_uV": 1000.0 * _pulse_sd(y[:N_END]),
        "top_noise_pct": 100.0 * _pulse_sd(y[-N_END:]) / rise,
        "_n_climb": float(hi - lo + 1),
        "_step_pct": 100.0 * float(np.median(np.diff(lx[lo : hi + 1]))) if hi > lo else np.nan,
    }


MEM_POINT = re.compile(r"^\s*MS\.\d+[\s=,:]+(\S+)\s+(\S+)\s*$")


def read_mem(path: Path) -> list[tuple[float, float]]:
    """Return the (stimulus, response) points of one .MEM scan in recorded order."""
    hits = (MEM_POINT.match(line) for line in path.read_text(encoding="latin-1").splitlines())
    return [(float(m[1].replace(",", ".")), float(m[2].replace(",", "."))) for m in hits if m]


def read_mem_folder(root: Path) -> dict[tuple[str, str, int], list[tuple[float, float]]]:
    """Read every scan in a stripped folder, dropping single scans that repeat one already in a pair."""
    raw: dict[tuple[str, str, int], list[tuple[float, float]]] = {}
    seen: set[tuple] = set()
    files = [f for f in root.rglob("*") if f.suffix.lower() == ".mem" and "unpaired" not in f.parts]
    repeats = 0
    for f in sorted(files, key=lambda f: (not f.stem.startswith("pair"), str(f))):  # pairs first
        pts = read_mem(f)
        pair = re.fullmatch(r"(pair\d+)_(test|retest)", f.stem)
        if pair:
            key = (pair[1], "HC", 1 if pair[2] == "test" else 2)
        else:
            group = f.parent.name.split()[0].upper()
            if group not in ("HC", "ALS"):
                raise SystemExit("Each subfolder of single scans must start with HC or ALS")
            key = (f.stem, group, 1)
            if tuple(pts) in seen:
                repeats += 1
                continue
        seen.add(tuple(pts))
        raw[key] = pts
    if repeats:
        print(f"Left out {repeats} single scans that are exact copies of a scan already loaded.")
    return raw


def read_csv(path: Path) -> dict[tuple[str, str, int], list[tuple[float, float]]]:
    """Read the one-line-per-stimulus CSV."""
    raw: dict[tuple[str, str, int], list[tuple[float, float]]] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        need = {"subject", "group", "visit", "stim_mA", "amp_mV"}
        if not need <= set(reader.fieldnames or []):
            raise SystemExit(f"The CSV needs these columns: {', '.join(sorted(need))}")
        for row in reader:
            group = row["group"].strip().upper()
            if group not in ("HC", "ALS"):
                raise SystemExit("The group column may only contain HC or ALS")
            key = (row["subject"].strip(), group, int(row["visit"]))
            raw.setdefault(key, []).append((float(row["stim_mA"]), float(row["amp_mV"])))
    return raw


def load_real(path: Path) -> tuple[list[Scan], int]:
    """Measure every real scan; also return the number that could not be measured."""
    raw = read_mem_folder(path) if path.is_dir() else read_csv(path)
    scans, skipped = [], 0
    for (subject, group, visit), pts in raw.items():
        arr = np.asarray(pts)
        values = measure_scan(arr[:, 0], arr[:, 1])
        if values is None:
            skipped += 1
        else:
            scans.append(Scan(subject, group, visit, values))
    if not scans:
        raise SystemExit("No scan could be measured: amp_mV must be in mV with the response positive")
    if np.median([s.values["height_mV"] for s in scans]) > 100:
        raise SystemExit("Amplitudes look like microvolts; amp_mV must be in millivolts")
    return scans, skipped


def load_simulated(paths: list[Path], muscle: str) -> list[Scan]:
    """Read sim.batch files; people without unit loss count as HC, the rest as ALS."""
    scans = []
    for k, path in enumerate(paths):
        with np.load(path) as z:
            data = {n: z[n] for n in z.files if n.split("_", 1)[-1] in ("stim_mA", "resp_mV", "len")}
            muscle_id, loss = z["muscle_id"], z["loss_fraction"]
        for i in np.flatnonzero(muscle_id == MUSCLE_ID_MAP[muscle]):
            for visit in (1, 2):
                if f"v{visit}_len" not in data:
                    continue
                n = int(data[f"v{visit}_len"][i])
                values = measure_scan(data[f"v{visit}_stim_mA"][i, :n], data[f"v{visit}_resp_mV"][i, :n])
                if values is not None:
                    scans.append(Scan(f"sim{k}-{i}", "ALS" if loss[i] > 0 else "HC", visit, values))
    return scans


def is_clinic(paths: list[Path]) -> bool:
    """True if every simulated file is a realistic clinic, so its ALS people can be compared as a group."""
    flags = []
    for path in paths:
        with np.load(path) as z:
            flags.append("clinic" in z.files and bool(z["clinic"]))
    return all(flags)


def is_locked(subject: str) -> bool:
    """Assign a person to the locked half from their ID alone, so the split never changes."""
    return int(hashlib.sha256(f"{SPLIT_SALT}|{subject}".encode()).hexdigest(), 16) % 2 == 1


def table(scans: list[Scan], group: str, visit: int = 1) -> np.ndarray:
    """Return a people x features array for one group and visit, logged where that makes sense."""
    rows = [[s.values[f] for f in FEATURES] for s in scans if s.group == group and s.visit == visit]
    out = np.asarray(rows, dtype=float).reshape(-1, len(FEATURES))
    for j, f in enumerate(FEATURES):
        if f not in SIGNED:
            out[:, j] = np.log(np.maximum(out[:, j], 1e-3))
    return out


def retest_changes(scans: list[Scan], group: str = "HC") -> np.ndarray:
    """Return visit-2 minus visit-1 log changes for everyone in the group with both visits."""
    by_person: dict[str, dict[int, Scan]] = {}
    for s in scans:
        if s.group == group:
            by_person.setdefault(s.subject, {})[s.visit] = s
    rows = [
        [np.log(p[2].values[f] / p[1].values[f]) for f in RETEST]
        for p in by_person.values()
        if 1 in p and 2 in p
    ]
    return np.asarray(rows, dtype=float).reshape(-1, len(RETEST))


def chance_higher(real: np.ndarray, sim: np.ndarray) -> float:
    """Return the chance that a random simulated value exceeds a random real one (ties count half)."""
    srt = np.sort(real)
    return float((np.searchsorted(srt, sim, "left") + np.searchsorted(srt, sim, "right")).mean() / (2 * real.size))


def _spread(v: np.ndarray) -> float:
    """Average distance from the median: steadier than quartiles in groups of about 100."""
    return max(float(np.abs(v - np.median(v)).mean()), 1e-9)


def _judge(ci: tuple[float, float], lo: float, hi: float) -> str:
    """Pass if the whole interval is inside the limits, fail if it is all outside, else unclear."""
    if lo <= ci[0] and ci[1] <= hi:
        return "pass"
    return "fail" if ci[1] < lo or ci[0] > hi else "unclear"


def compare_feature(
    real: np.ndarray, sim: np.ndarray, rng: np.random.Generator, paired: bool = False, spread_only: bool = False
) -> dict[str, object]:
    """Compare one feature between real and simulated people with bootstrap 90 % intervals."""
    shifts, ratios = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, real.size, real.size)
        j = i if paired else rng.integers(0, sim.size, sim.size)
        shifts.append(chance_higher(real[i], sim[j]))
        ratios.append(_spread(sim[j]) / _spread(real[i]))
    shift_ci = tuple(np.percentile(shifts, [5, 95]).tolist())
    ratio_ci = tuple(np.percentile(ratios, [5, 95]).tolist())
    ratio = _spread(sim) / _spread(real)
    shift = chance_higher(real, sim)
    v_shift = "pass" if spread_only else _judge(shift_ci, 0.5 - SHIFT_LIMIT, 0.5 + SHIFT_LIMIT)
    v_spread = _judge(ratio_ci, 1.0 / SPREAD_LIMIT, SPREAD_LIMIT)
    notes = []
    if v_shift == "fail":
        notes.append("simulated too high" if shift > 0.5 else "simulated too low")
    if v_spread == "fail":
        notes.append("simulated too varied" if ratio > 1 else "simulated too uniform")
    verdict = "fail" if "fail" in (v_shift, v_spread) else "unclear" if "unclear" in (v_shift, v_spread) else "pass"
    return {
        "verdict": verdict,
        "note": ", ".join(notes),
        "chance_sim_higher": shift,
        "chance_ci90": shift_ci,
        "spread_ratio": ratio,
        "spread_ci90": ratio_ci,
        "real_quartiles": np.percentile(real, [25, 50, 75]).tolist(),
        "sim_quartiles": np.percentile(sim, [25, 50, 75]).tolist(),
    }


def _expand(x: np.ndarray, centre: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Standardise features and add squares and pairwise products, so unusual combinations count."""
    z = np.clip((x - centre) / scale, -4, 4)
    i, j = np.triu_indices(z.shape[1])
    return np.hstack([np.ones((len(z), 1)), z, z[:, i] * z[:, j]])


def spot_the_fake(
    real: np.ndarray, sim: np.ndarray, rng: np.random.Generator, picks: np.ndarray | None = None
) -> dict[str, object]:
    """Average the classifier test over several draws of simulated people, or over the given look-alikes."""
    runs = [_spot_once(real, sim if picks is None else sim[picks[:, k]], rng) for k in range(N_DRAWS)]
    picks, low, high, people = (float(np.mean(c)) for c in zip(*runs))
    return {
        "verdict": "pass" if high <= SPOT_LIMIT else "fail" if low > SPOT_LIMIT else "unclear",
        "picks_fake": picks,
        "ci90": (low, high),
        "people_each": int(people),
    }


def _spot_once(real: np.ndarray, sim: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float, int]:
    """Cross-validate a classifier told to separate real from simulated people (equal numbers)."""
    n = min(len(real), len(sim))
    real, sim = real[rng.permutation(len(real))[:n]], sim[rng.permutation(len(sim))[:n]]
    x, y = np.vstack([real, sim]), np.r_[np.zeros(n), np.ones(n)]
    score = np.zeros(2 * n)
    for _ in range(3):
        fold = np.r_[rng.permutation(n) % 5, rng.permutation(n) % 5]
        for k in range(5):
            tr = fold != k
            centre = np.median(x[tr], axis=0)
            scale = np.maximum(np.std(x[tr], axis=0), 1e-6)
            a, b = _expand(x[tr], centre, scale), _expand(x[~tr], centre, scale)
            ridge = np.full(a.shape[1], 5.0)
            ridge[0] = 1e-6
            w = np.zeros(a.shape[1])
            for _ in range(25):
                p = 1.0 / (1.0 + np.exp(-np.clip(a @ w, -30, 30)))
                hess = (a * (p * (1 - p))[:, None]).T @ a + np.diag(ridge)
                step = np.linalg.solve(hess, a.T @ (y[tr] - p) - ridge * w)
                w += step
                if np.abs(step).max() < 1e-6:
                    break
            score[~tr] += b @ w
    boots = [chance_higher(rng.choice(score[:n], n), rng.choice(score[n:], n)) for _ in range(N_BOOT)]
    low, high = np.percentile(boots, [5, 95])
    return chance_higher(score[:n], score[n:]), float(low), float(high), n


def match_lookalikes(
    real: np.ndarray, sim: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, float]:
    """Give each real scan N_DRAWS simulated look-alikes of similar height and smoothness, picked at random.

    Returns the real rows matched in every draw, their simulated rows (people x draws), and the share of real
    scans with any simulated scan that close. One simulated scan is used at most once per draw.
    """
    cols = [list(FEATURES).index(f) for f in MATCH_ON]
    scale = np.maximum(np.std(real[:, cols], axis=0), 1e-6)
    r, s = real[:, cols] / scale, sim[:, cols] / scale
    near = [np.flatnonzero(np.hypot(*(s - row).T) <= MATCH_CALIPER) for row in r]
    picks = np.full((len(r), N_DRAWS), -1)
    for k in range(N_DRAWS):
        free = np.ones(len(s), dtype=bool)
        for i in rng.permutation(len(r)):
            options = near[i][free[near[i]]]
            if options.size:
                picks[i, k] = rng.choice(options)
                free[picks[i, k]] = False
    rows = np.flatnonzero((picks >= 0).all(axis=1))
    return rows, picks[rows], float(np.mean([n.size > 0 for n in near]))


def compare_all(real: list[Scan], sim: list[Scan], als_as_group: bool = False, seed: int = 1) -> dict[str, object]:
    """Run every comparison and return verdicts with group-level numbers."""
    rng = np.random.default_rng(seed)
    names = list(FEATURES)
    out: dict[str, object] = {}

    def _protocol(scans: list[Scan]) -> dict[str, float]:
        return {k: float(np.nanmedian([s.values[k] for s in scans])) for k in ("_n_climb", "_step_pct")}

    out["protocol"] = {"real": _protocol(real), "sim": _protocol(sim)}
    for group in ("HC", "ALS"):
        r, s = table(real, group), table(sim, group)
        if len(r) < MIN_PEOPLE or len(s) < MIN_PEOPLE:
            out[group] = {"skipped": f"needs at least {MIN_PEOPLE} real and {MIN_PEOPLE} simulated people"}
            continue
        res: dict[str, object] = {"n_real": len(r), "n_sim": len(s)}
        # The ALS mix of severities is arbitrary in a training batch, so it only counts for a realistic clinic.
        if group == "HC" or als_as_group:
            res["population"] = {f: compare_feature(r[:, j], s[:, j], rng) for j, f in enumerate(names)}
            res["population_spot"] = spot_the_fake(r, s, rng)
        ri, si, share = match_lookalikes(r, s, rng)
        res["coverage"] = {"verdict": "pass" if share >= COVER_LIMIT else "fail", "share": share}
        if len(ri) >= MIN_PEOPLE:
            rest = [j for j, f in enumerate(names) if f not in MATCH_ON]
            res["matched"] = {names[j]: compare_feature(r[ri, j], s[si, j], rng, paired=True) for j in rest}
            res["matched_spot"] = spot_the_fake(r[np.ix_(ri, rest)], s[:, rest], rng, picks=si)
        out[group] = res

    dr, ds = retest_changes(real), retest_changes(sim)
    if len(dr) >= MIN_PEOPLE and len(ds) >= MIN_PEOPLE:
        out["retest"] = {
            "n_real": len(dr),
            "features": {f: compare_feature(dr[:, j], ds[:, j], rng, spread_only=True) for j, f in enumerate(RETEST)},
        }
    return out


def render(res: dict[str, object], numbers: bool) -> str:
    """Format results; with numbers=False only verdicts and directions appear."""
    word = {"pass": "matches", "unclear": "too close to call", "fail": "OFF"}
    lines: list[str] = []

    def _features(title: str, block: dict[str, dict[str, object]]) -> None:
        lines.append(f"\n{title}")
        for f, c in block.items():
            line = f"  {FEATURES[f]:<48s} {word[c['verdict']]:<18s} {c['note']}"
            if numbers:
                un = (lambda v: v) if f in SIGNED or "changes" in title else np.exp
                rq, sq = un(np.asarray(c["real_quartiles"])), un(np.asarray(c["sim_quartiles"]))
                line = (
                    f"{line:<100s} | real {rq[1]:.3g} ({rq[0]:.3g} to {rq[2]:.3g}), simulated {sq[1]:.3g} "
                    f"({sq[0]:.3g} to {sq[2]:.3g}); simulated higher {100 * c['chance_sim_higher']:.0f}% of the time, "
                    f"spread x{c['spread_ratio']:.2f}"
                )
            lines.append(line.rstrip())

    def _spot(block: dict[str, object]) -> None:
        text = {"pass": "cannot reliably tell", "unclear": "too close to call", "fail": "CAN TELL THEM APART"}
        extra = ""
        if numbers:
            extra = (
                f" | picks the fake {100 * block['picks_fake']:.0f}% of the time "
                f"({100 * block['ci90'][0]:.0f} to {100 * block['ci90'][1]:.0f}), 50% = coin flip"
            )
        lines.append(f"  {'Spot-the-fake classifier':<48s} {text[block['verdict']]}{extra}")

    if numbers:
        p = res["protocol"]
        lines.append(
            f"Median step size: real {p['real']['_step_pct']:.2f}%, simulated {p['sim']['_step_pct']:.2f}% | "
            f"pulses in the climb: real {p['real']['_n_climb']:.0f}, simulated {p['sim']['_n_climb']:.0f}"
        )
    if res["protocol"]["real"]["_n_climb"] < N_CLIMB:
        lines.append(f"Warning: the typical real scan has fewer than {N_CLIMB} pulses in its climb; lower N_CLIMB.")
    for group, label in (("HC", "Healthy"), ("ALS", "ALS")):
        g = res[group]
        if "skipped" in g:
            lines.append(f"\n{label}: skipped, {g['skipped']}")
            continue
        if "population" in g:
            _features(f"{label} people as a group", g["population"])
            _spot(g["population_spot"])
        lines.append(f"\n{label} look-alikes (matched on height and smoothness)")
        cov = f" | {100 * g['coverage']['share']:.0f}% have one" if numbers else ""
        cov_word = "yes" if g["coverage"]["verdict"] == "pass" else "NO"
        lines.append(f"  {'Nearly every real scan has a simulated look-alike':<48s} {cov_word}{cov}")
        if "matched" in g:
            _features(f"{label} look-alikes: everything that was not matched", g["matched"])
            _spot(g["matched_spot"])
    if "retest" in res:
        _features("Healthy visit-to-visit changes (size of change only)", res["retest"]["features"])
    return "\n".join(lines)


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Compare simulated CMAP scans with real ones (scan level only).")
    ap.add_argument("--real", type=Path, required=True, help="Folder of stripped .MEM files, or a CSV")
    ap.add_argument("--sim", type=Path, nargs="+", required=True, help="One or more sim.batch .npz files")
    ap.add_argument("--muscle", default="APB", choices=sorted(MUSCLE_ID_MAP))
    ap.add_argument("--final", action="store_true", help="Use the locked half of the people; every use is logged")
    ap.add_argument("--show-numbers", action="store_true", help="Also print group-level numbers in the terminal")
    ap.add_argument("--out", type=Path, default=None, help="Report folder (default: runs/validation, or beside the CSV)")
    args = ap.parse_args()

    out_dir = args.out or (Path("runs/validation") if args.real.is_dir() else args.real.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    half = "locked" if args.final else "tuning"
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    real, skipped = load_real(args.real)
    real = [s for s in real if is_locked(s.subject) == args.final]
    if args.final:
        log = out_dir / "validation_locked_uses.txt"
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{stamp} {' '.join(p.name for p in args.sim)}\n")
        uses = len(log.read_text(encoding="utf-8").splitlines())
        print(f"Locked half opened {uses} time(s). Each look makes it a weaker test.")

    res = compare_all(real, load_simulated(args.sim, args.muscle), als_as_group=is_clinic(args.sim))
    header = f"Simulated vs real {args.muscle} CMAP scans, {half} half, {stamp}"
    stem = out_dir / f"validation_{half}"
    stem.with_suffix(".txt").write_text(f"{header}\n{render(res, numbers=True)}\n", encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(header)
    if skipped:
        print("Some real scans had no measurable climb and were left out.")
    print(render(res, numbers=args.show_numbers))
    print(f"\nGroup-level numbers saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
