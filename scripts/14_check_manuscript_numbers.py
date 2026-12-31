"""Re-derive every headline number in paper/manuscript_v2.md from the result CSVs.

The manuscript quotes about seventy figures. This script recomputes each one from the files
under `work/*/results/` and compares it with the value the manuscript states, so a stale number
fails loudly instead of being discovered by a reviewer.

    python scripts/14_check_manuscript_numbers.py [--root .]

Exit code 0 if every check passes, 1 otherwise.
"""
import argparse
import collections
import csv
import math
import os
import statistics as st
import sys

CHECKS = []


def check(label, got, want, tol, note=""):
    CHECKS.append((label, got, want, tol, note))


# ---------------------------------------------------------------- helpers
def read_multiheader(path):
    """Read a pandas two-row-header summary.csv. Returns (rows, colindex, nameindex)."""
    rows = list(csv.reader(open(path)))
    col = {(t, s): j for j, (t, s) in enumerate(zip(rows[0], rows[1]))}
    name = {n: j for j, n in enumerate(rows[2]) if n}
    return [r for r in rows[3:] if r and any(r)], col, name


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------- sections
def weinreb(root):
    rows, col, _ = read_multiheader(os.path.join(root, "work/weinreb/results/summary.csv"))
    by = {r[0]: r for r in rows}

    def g(model, metric, stat):
        return f(by[model][col[(metric, stat)]])

    # Section 4 table and abstract.
    for model, pcc, sd, n in [("v2_meanfield", 0.5007, 0.0031, 10),
                              ("prescient", 0.4746, 0.0150, 10),
                              ("ctrl_random", 0.5045, 0.0061, 2),
                              ("ctrl_shuffled", 0.4820, 0.0128, 5),
                              ("ctrl_off", 0.4685, 0.0155, 3),
                              ("v1", 0.4558, 0.0144, 3)]:
        check(f"Weinreb PCC {model}", g(model, "mc_pcc", "mean"), pcc, 5e-5)
        check(f"Weinreb SD  {model}", g(model, "mc_pcc", "std"), sd, 5e-5)
        check(f"Weinreb seeds {model}", g(model, "mc_pcc", "count"), n, 0)

    # The AUROC argument in the Discussion, against Yeo et al.'s published 0.692 / 0.771.
    check("AUROC v2 (vs Yeo ceiling 0.771)", g("v2_meanfield", "mc_auroc", "mean"), 0.818, 5e-4)
    # 0.7525 sits exactly on the three-decimal rounding boundary, hence the wider tolerance.
    check("AUROC weakest model nogradR (vs Yeo 0.692)",
          g("v2_mf_nogradR", "mc_auroc", "mean"), 0.753, 1e-3)

    # LR-method robustness: the three priors agree to within a few thousandths.
    liana = [g(f"v2_meanfield_{m}", "mc_pcc", "mean") for m in ("natmi", "cellphonedb", "cellchat")]
    check("LIANA prior spread (natmi/cpdb/cellchat)", max(liana) - min(liana), 0.003, 6e-4)

    # Statistics.
    seed = {(r["model"], r["ref"]): r
            for r in csv.DictReader(open(os.path.join(root, "work/weinreb/results/stats_seed.csv")))}
    boot = {(r["model"], r["ref"]): r
            for r in csv.DictReader(open(os.path.join(root, "work/weinreb/results/stats_bootstrap.csv")))}
    s = seed[("v2_meanfield", "prescient")]
    check("v2 vs PRESCIENT Cliff's delta", f(s["cliffs_delta"]), 1.00, 1e-9)
    check("v2 vs PRESCIENT Holm p", f(s["p_mannwhitney_holm"]), 0.0055, 5e-5)
    b = boot[("v2_meanfield", "prescient")]
    check("v2 vs PRESCIENT bootstrap dPCC", f(b["delta_pcc"]), 0.0305, 5e-5)
    check("v2 vs PRESCIENT CI low", f(b["ci_low"]), 0.0153, 5e-5)
    check("v2 vs PRESCIENT CI high", f(b["ci_high"]), 0.0462, 5e-5)
    check("v2 vs PRESCIENT bootstrap Holm p", f(b["p_one_sided_holm"]), 0.012, 5e-4)
    check("v2 vs signal-off dPCC", f(boot[("v2_meanfield", "ctrl_off")]["delta_pcc"]), 0.039, 5e-4)
    for model, d, lo, hi in [("ctrl_random", 0.0293, 0.0151, 0.0442),
                             ("ctrl_shuffled", 0.0138, -0.0019, 0.0300),
                             ("ctrl_off", -0.0089, -0.0146, -0.0032),
                             ("v1", -0.0208, -0.0282, -0.0137)]:
        r = boot[(model, "prescient")]
        check(f"table dPCC {model}", f(r["delta_pcc"]), d, 5e-5)
        check(f"table CI   {model}", f(r["ci_low"]), lo, 5e-5)
        check(f"table CI   {model} hi", f(r["ci_high"]), hi, 5e-5)

    # Baselines. Rows whose condition is an interpolation have no fate metrics: exclude them,
    # which is the error this script was written after finding.
    g2 = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(root, "work/weinreb/results/baselines_long.csv"))):
        if r["mc_pcc"]:
            g2[r["model"]].append(f(r["mc_pcc"]))
    # The official PRESCIENT package, trained on our data and scored by our pipeline (stage PO).
    off = list(csv.DictReader(open(os.path.join(root, "work/weinreb/results/prescient_official_long.csv"))))
    op = [f(r["mc_pcc"]) for r in off]
    oa = [f(r["mc_auroc"]) for r in off]
    check("official PRESCIENT PCC", st.mean(op), 0.375, 5e-4)
    check("official PRESCIENT PCC sd", st.stdev(op), 0.014, 5e-4)
    check("official PRESCIENT AUROC", st.mean(oa), 0.731, 5e-4)
    check("official PRESCIENT AUROC sd", st.stdev(oa), 0.021, 5e-4)
    check("official PRESCIENT seeds", len(op), 3, 0)
    # The two claims the Discussion rests on: the benchmark explains 0.028, the implementation 0.100.
    check("benchmark effect (0.347 published -> official on ours)", st.mean(op) - 0.347, 0.028, 1e-3)
    check("implementation effect (official -> our re-implementation)",
          g("prescient", "mc_pcc", "mean") - st.mean(op), 0.100, 1e-3)
    check("official PRESCIENT stays below Yeo's 0.771 AUROC ceiling", 0.771 - st.mean(oa), 0.040, 1e-3)

    for model, mean, sd in [("WOT", 0.491, 0.007), ("OT-CFM", 0.275, 0.030),
                            ("OT-CFM-SDE", 0.310, 0.012)]:
        check(f"baseline PCC {model}", st.mean(g2[model]), mean, 5e-4)
        check(f"baseline SD  {model}", st.stdev(g2[model]), sd, 5e-4)
        check(f"baseline seeds {model}", len(g2[model]), 3, 0)


def synthetic(root):
    rows = list(csv.DictReader(open(os.path.join(root, "work/synthetic/results/synthetic_summary.csv"))))
    conds = ("e0.0", "e0.5", "e1.0")

    def series(beta, model, field):
        d = {r["condition"]: f(r[field]) for r in rows if r["beta"] == beta and r["model"] == model}
        return [d[c] for c in conds if c in d]

    # beta = 1.5: the dose response. "MAE" in the manuscript is the fate_mean_err column,
    # the mean per-progenitor error, not |mean_pred - mean_true|.
    check("synthetic true dose 0.0", series("1.5", "v2_meanfield", "mean_true")[0], 0.455, 5e-4)
    check("synthetic true dose 0.5", series("1.5", "v2_meanfield", "mean_true")[1], 0.127, 5e-4)
    check("synthetic true dose 1.0", series("1.5", "v2_meanfield", "mean_true")[2], 0.032, 5e-4)
    pred = series("1.5", "v2_meanfield", "mean_pred")
    for i, want in enumerate((0.433, 0.056, 0.027)):
        check(f"synthetic v2 pred dose {conds[i]}", pred[i], want, 5e-4)
    for model, want in [("v2_meanfield", 0.037), ("prescient", 0.144),
                        ("ctrl_off", 0.144), ("v2_local", 0.150),
                        ("v2_mf_sparse", 0.035), ("ctrl_shuffled", 0.035)]:
        e = series("1.5", model, "fate_mean_err")
        check(f"synthetic MAE {model}", st.mean(e), want, 5e-4)
    for model in ("prescient", "ctrl_off", "v2_local"):
        p = series("1.5", model, "mean_pred")
        check(f"synthetic spread {model} is zero", max(p) - min(p), 0.0, 1e-9)

    # beta = 0: the null must stay flat.
    check("synthetic null true", series("0.0", "v2_meanfield", "mean_true")[0], 0.506, 5e-4)
    p0 = series("0.0", "v2_meanfield", "mean_pred")
    for i, want in enumerate((0.584, 0.582, 0.580)):
        check(f"synthetic null v2 pred {conds[i]}", p0[i], want, 5e-4)
    check("synthetic null v2 spread", max(p0) - min(p0), 0.004, 5e-4)

    # Three seeds per model.
    bench = list(csv.DictReader(open(os.path.join(root, "work/synthetic/results/synthetic_benchmark.csv"))))
    check("synthetic seeds", len({r["seed"] for r in bench}), 3, 0)


def cytokine(root):
    rows = list(csv.reader(open(os.path.join(root, "work/cytokine/results/cytokine_shifts_summary.csv"))))
    col = {(t, s): j for j, (t, s) in enumerate(zip(rows[0], rows[1]))}
    name = {n: j for j, n in enumerate(rows[2]) if n}
    g = collections.defaultdict(list)
    for r in rows[3:]:
        if not r or not r[name["model"]]:
            continue
        g[r[name["model"]]].append((f(r[name["obs_mean"]]), f(r[col[("pred_mean", "mean")]])))

    def corr(model):
        v = g[model]
        return pearson([a for a, _ in v], [b for _, b in v])

    def absmean(model, which):
        v = g[model]
        return st.mean([abs(p[which]) for p in v])

    check("cytokine pairs", len(g["v2_meanfield"]), 10, 0)
    check("cytokine corr v2", corr("v2_meanfield"), 0.781, 5e-4)
    check("cytokine corr prescient", corr("prescient"), 0.060, 5e-4)
    check("cytokine corr ctrl_random", corr("ctrl_random"), 0.744, 5e-4)
    check("cytokine corr ctrl_shuffled", corr("ctrl_shuffled"), 0.716, 5e-4)
    check("cytokine observed mean |shift|", absmean("v2_meanfield", 0), 0.080, 5e-4)
    check("cytokine v2 predicted mean |shift|", absmean("v2_meanfield", 1), 0.308, 5e-4,
          "about 4x the observed magnitude: the calibration failure reported in section 5")
    check("cytokine prescient predicted mean |shift|", absmean("prescient", 1), 0.002, 5e-4)
    v = g["v2_meanfield"]
    check("cytokine v2 sign agreement", sum(1 for a, b in v if (a > 0) == (b > 0)), 9, 0)
    for medium, want in [("Epo", 0.579), ("Gcsf", 0.729), ("Mcsf", 0.063)]:
        check(f"cytokine leave-one-medium-out {medium}", corr(f"v2_meanfield_loco_{medium}"), want, 5e-4)


def neural_tube(root):
    rows = list(csv.reader(open(os.path.join(root, "work/neural_tube/results/summary.csv"))))
    col = {(t, s): j for j, (t, s) in enumerate(zip(rows[0], rows[1]))}
    times = sorted({t for t in rows[0] if t.startswith("w1_")}, key=lambda s: float(s[4:]))
    models = [(r[0], r) for r in rows[3:] if r and r[0]]
    wins = collections.Counter()
    for t in times:
        vals = [(f(r[col[(t, "mean")]]), m) for m, r in models]
        wins[min(vals)[1]] += 1
    check("neural tube time points", len(times), 9, 0)
    check("neural tube v2 closest count", wins["v2_meanfield"], 7, 0)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    for section in (weinreb, synthetic, cytokine, neural_tube):
        try:
            section(a.root)
        except (FileNotFoundError, KeyError, ValueError, IndexError) as e:
            check(f"[{section.__name__}] could not run", 1, 0, 0, f"{type(e).__name__}: {e}")

    bad = 0
    width = max(len(c[0]) for c in CHECKS)
    for label, got, want, tol, note in CHECKS:
        ok = isinstance(got, (int, float)) and abs(got - want) <= tol
        bad += not ok
        mark = "ok  " if ok else "FAIL"
        line = f"{mark} {label:{width}}  got {got:>10.4f}  manuscript {want:>9.4f}"
        if not ok:
            line += f"  (tol {tol})"
        print(line)
        if note:
            print(f"     {note}")
    print()
    print(f"{len(CHECKS) - bad}/{len(CHECKS)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
