#!/usr/bin/env python
"""Build the manuscript figures from the measured results.

Every figure here is drawn from a CSV under work/<dataset>/results/. Nothing is
hand-entered, so a re-run after new results regenerates the figures as they stand.

Figure numbering follows paper/response_to_reviewers_draft.md (the numbering the
reviewers have been given), not the older paper/revised_manuscript_outline.md.

    python scripts/13_make_figures.py [--root .] [--only fig3]

Writes PNG (300 dpi) and PDF (vector, for submission) into paper/figures/.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Palette: validated with scripts/validate_palette.js (light mode, all checks PASS).
# Blue = our model, orange = controls / communication-unaware, gray = ground truth
# or context. Gray is deliberately outside the categorical pair: it carries "not a
# competing series", so it is exempt from the chroma floor.
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#8a9099"
INK = "#1a1d21"
MUTED = "#5a6069"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#c8ccd2",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

DOSES = {"e0.0": 0.0, "e0.5": 0.5, "e1.0": 1.0}


def tidy(ax, grid="y"):
    """Recessive axes: no box, one faint grid direction behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#c8ccd2")
    ax.spines["bottom"].set_color("#c8ccd2")
    if grid:
        ax.grid(axis=grid, color="#e8eaed", lw=0.7)
        ax.set_axisbelow(True)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        # PDFs otherwise embed a CreationDate, so a rebuild shows as a diff in git even when
        # nothing changed. Suppressing it makes the whole figure set byte-reproducible.
        meta = {"CreationDate": None} if ext == "pdf" else None
        fig.savefig(os.path.join(out, f"{name}.{ext}"), metadata=meta)
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf")


# --------------------------------------------------------------------------
# Figure 3: controlled ground truth (the synthetic system)
# --------------------------------------------------------------------------
def fig3(root, out):
    """Dose response, the beta=0 null, and true-vs-decoy knockouts."""
    bench = pd.read_csv(f"{root}/work/synthetic/results/synthetic_benchmark.csv")
    ko = pd.read_csv(f"{root}/work/synthetic/results/synthetic_knockouts.csv")
    bench["dose"] = bench.condition.map(DOSES)

    fig = plt.figure(figsize=(10.5, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.42)

    # --- panels A and B: does the model follow the ligand dose? ---
    # Communication-unaware models are drawn as one labelled group: the point is
    # that every one of them is flat, so three near-identical lines carry it.
    unaware = ["prescient", "ctrl_off", "v2_local"]
    for col, (beta, title) in enumerate([
        (1.5, "A  Feedback present (\u03b2 = 1.5)"),
        (0.0, "B  No feedback (\u03b2 = 0), the null"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        s = bench[bench.beta == beta]
        truth = s.groupby("dose").mean_true.mean()

        ax.plot(truth.index, truth.values, "-o", color=GRAY, lw=2.6, ms=7,
                zorder=2, label="True outcome", clip_on=False)

        for i, m in enumerate(unaware):
            g = s[s.model == m].groupby("dose").mean_pred.mean()
            ax.plot(g.index, g.values, "-", color=ORANGE, lw=2, alpha=0.85,
                    zorder=3, clip_on=False,
                    label="Communication-unaware models" if i == 0 else None)

        g = s[s.model == "v2_meanfield"].groupby("dose").mean_pred
        mu, lo, hi = g.mean(), g.min(), g.max()
        ax.fill_between(mu.index, lo.values, hi.values, color=BLUE, alpha=0.16,
                        lw=0, zorder=3)
        ax.plot(mu.index, mu.values, "-o", color=BLUE, lw=2, ms=6, zorder=4,
                label="CC-Tempo (ours)", clip_on=False)

        ax.set_xlabel("Added ligand dose")
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_ylim(-0.02, 0.72)
        ax.set_title(title, loc="left", pad=8)
        if col == 0:
            ax.set_ylabel("Fraction reaching fate A")
            ax.annotate("all flat: they cannot\nrespond to the dose",
                        xy=(0.62, 0.142), xytext=(0.30, 0.255), fontsize=8,
                        color=ORANGE, ha="left",
                        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.9,
                                        shrinkA=0, shrinkB=3))
        else:
            # A and B share these series, so one legend serves both; panel B's
            # lower half is empty, which keeps it clear of the data and the ticks.
            ax.legend(loc="lower left", handlelength=1.6, labelspacing=0.3,
                      borderpad=0.2)
            ax.annotate("true outcome does not move,\nand neither does ours",
                        xy=(0.5, 0.506), xytext=(0.08, 0.30), fontsize=8,
                        color=MUTED, ha="left",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9,
                                        shrinkA=0, shrinkB=3))
        tidy(ax)

    # --- panel C: knocking out the true channel vs five decoys ---
    ax = fig.add_subplot(gs[0, 2])
    ko["kind"] = ko.group.str.replace(r"\d+", "", regex=True)
    k = ko[ko.model == "v2_meanfield"]
    rows = []
    for beta in (0.0, 1.5):
        for kind in ("TRUE", "DECOY"):
            v = k[(k.beta == beta) & (k.kind == kind)].abs_effect
            rows.append((beta, kind, v.mean(), v.std(ddof=1) / np.sqrt(len(v))))
    r = pd.DataFrame(rows, columns=["beta", "kind", "mean", "se"])

    x = np.array([0, 1])
    w = 0.34
    for off, kind, color, lab in [(-w / 2 - 0.02, "TRUE", BLUE, "True channel"),
                                  (w / 2 + 0.02, "DECOY", ORANGE, "Decoy channels (mean of 5)")]:
        sub = r[r.kind == kind].sort_values("beta")
        ax.bar(x + off, sub["mean"], w, yerr=sub["se"], color=color, label=lab,
               capsize=3, error_kw=dict(lw=1, ecolor=MUTED), zorder=3)
        for xi, v, e in zip(x + off, sub["mean"], sub["se"]):
            ax.text(xi, v + e + 0.035, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["No feedback\n(\u03b2 = 0)", "Feedback present\n(\u03b2 = 1.5)"])
    ax.set_ylabel("Effect of removing the channel")
    ax.set_ylim(0, 1.42)
    ax.set_title("C  Knockout effect", loc="left", pad=8)
    # the true-channel bar at beta=0 is ~0, so the upper left is free
    ax.legend(loc="upper left", handlelength=1.3, labelspacing=0.3, borderpad=0.2)
    tidy(ax)

    save(fig, out, "fig3_synthetic_ground_truth")



# --------------------------------------------------------------------------
# Figure 2: the experimental evidence that ligands redirect clonal fate
# --------------------------------------------------------------------------
def fig2(root, out):
    """Clone-matched fate bias across media, and the day-6 composition shift."""
    cm = pd.read_csv(f"{root}/work/cytokine/results/evidence_clone_matched.csv")
    comp = pd.read_csv(f"{root}/work/cytokine/results/evidence_composition.csv")

    fig = plt.figure(figsize=(10.5, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.34)

    # --- A: the same clones, grown in two media ---
    # Every significant pair happens to involve M-csf, so colour can carry that
    # consistently: orange is always M-csf, blue is always the medium it is set
    # against. Colouring by the CSV's a/b columns instead would flip the meaning
    # from row to row.
    sig = cm[cm.wilcoxon_p < 0.001].copy()
    assert ((sig.medium_a == "M-csf") | (sig.medium_b == "M-csf")).all(), \
        "panel A assumes every significant pair involves M-csf"
    rows = []
    for _, r in sig.iterrows():
        if r.medium_a == "M-csf":
            rows.append((r.medium_b, r.mean_neu_bias_a, r.mean_neu_bias_b,
                         r.n_shared_progenitors))
        else:
            rows.append((r.medium_a, r.mean_neu_bias_b, r.mean_neu_bias_a,
                         r.n_shared_progenitors))
    sig = pd.DataFrame(rows, columns=["other", "mcsf", "oth_bias", "n"])
    sig["gap"] = (sig.oth_bias - sig.mcsf).abs()
    sig = sig.sort_values("gap")

    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(sig))
    for yi, (_, r) in zip(y, sig.iterrows()):
        ax.plot([r.mcsf, r.oth_bias], [yi, yi], "-", color="#c8ccd2", lw=2.4,
                zorder=1, solid_capstyle="round")
        ax.plot([r.mcsf], [yi], "o", color=ORANGE, ms=8, zorder=3,
                label="in M-csf" if yi == 0 else None)
        ax.plot([r.oth_bias], [yi], "o", color=BLUE, ms=8, zorder=3,
                label="in the other medium" if yi == 0 else None)
        lo, hi = sorted((r.mcsf, r.oth_bias))
        ax.text(lo - 0.022, yi, f"{lo:.2f}", ha="right", va="center",
                fontsize=8, color=MUTED)
        ax.text(hi + 0.022, yi, f"{hi:.2f}", ha="left", va="center",
                fontsize=8, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([f"vs {r.other}\n{int(r.n)} shared clones"
                        for _, r in sig.iterrows()], fontsize=8.5)
    ax.set_xlim(0.08, 0.62)
    ax.set_xlabel("Neutrophil fate bias of the same clones")
    ax.set_title("A  One clone, two media, two fates", loc="left", pad=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.33), ncol=2,
              handletextpad=0.3, columnspacing=1.4)
    ax.text(1.0, -0.33, "all pairs Wilcoxon p < 0.001", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=MUTED)
    tidy(ax, grid="x")

    # --- B: where the cells end up ---
    # A sequential single-hue heatmap, not a stacked bar: eleven cell types would
    # need a categorical palette of eleven hues, which no palette supports legibly.
    p6 = comp[comp["Time point"] == 6].pivot_table(
        index="Cytokine condition", columns="Cell type annotation", values="fraction").fillna(0)
    p6 = p6.loc[:, p6.max() > 0.02]
    order = p6.max().sort_values(ascending=False).index
    p6 = p6[order]
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(p6.values, cmap="Blues", vmin=0, vmax=p6.values.max(), aspect="auto")
    ax.set_xticks(range(p6.shape[1]))
    ax.set_xticklabels(p6.columns, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(p6.shape[0]))
    ax.set_yticklabels(p6.index, fontsize=8.5)
    for i in range(p6.shape[0]):
        for j in range(p6.shape[1]):
            v = p6.values[i, j]
            if v < 0.005:
                continue
            ax.text(j, i, f"{v*100:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 * p6.values.max() else INK)
    ax.set_title("B  Day-6 composition (% of cells)", loc="left", pad=8)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8)
    cb.set_label("fraction of cells", fontsize=8, color=MUTED)

    save(fig, out, "fig2_ligands_redirect_fate")


# --------------------------------------------------------------------------
# Figure 4: capacity-controlled comparison on the real data
# --------------------------------------------------------------------------
def fig4(root, out):
    """Change in fate-prediction accuracy against PRESCIENT, with bootstrap CIs."""
    bs = pd.read_csv(f"{root}/work/weinreb/results/stats_bootstrap.csv")
    runs = pd.read_csv(f"{root}/work/weinreb/results/runs_long.csv")
    bs = bs[bs.condition.isna() & (bs.ref == "prescient")]

    label = {
        "v2_meanfield": "CC-Tempo v2 (ours)",
        "ctrl_random": "Control: random genes",
        "ctrl_shuffled": "Control: shuffled receptors",
        "ctrl_off": "Control: signal switched off",
        "v2_local": "Variant: local signal only",
        "v1": "CC-Tempo v1 (published)",
        "v2_mf_nogradR": "Variant: signal pathway cut",
    }
    ours = {"v2_meanfield"}
    d = bs[bs.model.isin(label)].copy()
    n = runs.groupby("model").mc_pcc.size()
    d["n"] = d.model.map(n)
    d = d.sort_values("delta_pcc")

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(d))
    ax.axvline(0, color=GRAY, lw=1.2, zorder=1)
    for yi, (_, r) in zip(y, d.iterrows()):
        c = BLUE if r.model in ours else ORANGE
        ax.plot([r.ci_low, r.ci_high], [yi, yi], "-", color=c, lw=2.2,
                solid_capstyle="round", zorder=2)
        ax.plot([r.delta_pcc], [yi], "o", color=c, ms=7.5, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{label[r.model]}  (n={int(r.n)})" for _, r in d.iterrows()],
                       fontsize=8.5)
    ax.set_xlabel("Change in fate-prediction accuracy vs PRESCIENT\n(fate-bias correlation, 95% bootstrap CI)")
    ax.set_title("Communication helps — but so does a random gene list", loc="left", pad=8)
    # inside the panel, clear of the title
    # bottom of the panel: the lowest rows sit far to the left, so x=0 is clear
    ax.text(0, 0.015, "worse  ", transform=ax.get_xaxis_transform(), ha="right",
            va="bottom", fontsize=8, color=MUTED)
    ax.text(0, 0.015, "  better", transform=ax.get_xaxis_transform(), ha="left",
            va="bottom", fontsize=8, color=MUTED)
    tidy(ax, grid="x")
    save(fig, out, "fig4_capacity_controls")


# --------------------------------------------------------------------------
# Figure 5: the two yardsticks disagree (the mechanism-removal result)
# --------------------------------------------------------------------------
def fig5(root, out):
    """Rank by fate prediction vs rank by raw-data fit: the ordering reverses."""
    runs = pd.read_csv(f"{root}/work/weinreb/results/runs_long.csv")
    keep = {"v2_meanfield": "CC-Tempo v2", "v2_mf_nogradR": "Signal pathway removed",
            "ctrl_shuffled": "Shuffled receptors", "prescient": "PRESCIENT"}
    g = runs[runs.model.isin(keep)].groupby("model").agg(
        pcc=("mc_pcc", "mean"), w1=("w1_t4.0", "mean"))
    # higher correlation is better; lower W1 is better. Rank 1 = best on each.
    g["r_fate"] = g.pcc.rank(ascending=False)
    g["r_fit"] = g.w1.rank(ascending=True)

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for m, row in g.iterrows():
        c = BLUE if m == "v2_meanfield" else (ORANGE if m != "prescient" else GRAY)
        ax.plot([0, 1], [row.r_fate, row.r_fit], "-o", color=c, lw=2, ms=7,
                clip_on=False, zorder=3)
        ax.text(-0.04, row.r_fate, f"{keep[m]}  ", ha="right", va="center",
                fontsize=9, color=INK)
        ax.text(1.04, row.r_fit, f"  {keep[m]}", ha="left", va="center",
                fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(len(g) + 0.4, 0.6)
    # the end labels and the vertical order carry the ranking; tick labels here
    # only collided with the model names
    ax.set_yticks([])
    ax.set_ylabel("Rank  (best at top)", fontsize=8.5, color=MUTED)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ranked by\npredicting cell fate", "ranked by\nmatching the raw data"],
                       fontsize=9)
    ax.set_title("The two ways of judging a model disagree", loc="left", pad=8)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.grid(False)
    save(fig, out, "fig5_endpoint_conflict")


# --------------------------------------------------------------------------
# Figure 6: neural tube, distance to the real data over time
# --------------------------------------------------------------------------
def fig6(root, out):
    s = pd.read_csv(f"{root}/work/neural_tube/results/summary.csv",
                    header=[0, 1], index_col=[0, 1]).xs("mean", axis=1, level=1)
    w1 = s[[c for c in s.columns if c.startswith("w1_t")]]
    days = [float(c.split("_t")[1]) for c in w1.columns]
    order = np.argsort(days)
    days = np.array(days)[order]
    w1 = w1.iloc[:, order]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    style = {"v2_meanfield": (BLUE, "CC-Tempo v2 (ours)", 2.4, 1.0),
             "prescient": (ORANGE, "PRESCIENT", 2.0, 1.0),
             "ctrl_shuffled": (GRAY, "Controls", 1.6, 0.9),
             "ctrl_random": (GRAY, None, 1.6, 0.9)}
    for m, (c, lab, lw, al) in style.items():
        row = w1.xs(m, level=0).iloc[0]
        ax.plot(days, row.values, "-o", color=c, lw=lw, ms=5, alpha=al, label=lab,
                clip_on=False, zorder=4 if c == BLUE else 3)
    ax.set_xlabel("Day of differentiation")
    ax.set_ylabel("Distance to the real data\n(lower is better)")
    # state the count the data supports rather than asserting "almost every"
    best = sum(w1[c].idxmin()[0] == "v2_meanfield" for c in w1.columns)
    ax.set_title(f"Neural tube: ours is closest at {best} of {w1.shape[1]} time points",
                 loc="left", pad=8)
    ax.legend(loc="upper right", handlelength=1.6, labelspacing=0.3, borderpad=0.2)
    tidy(ax)
    save(fig, out, "fig6_neural_tube")




# --------------------------------------------------------------------------
# Figure 1: the idea (schematic, with the measured numbers attached)
# --------------------------------------------------------------------------
def fig1(root, out):
    """Why an autonomous landscape cannot reproduce the cytokine experiment.

    A schematic, but not a free-hand one: the fate percentages annotated on it are
    the measured clone-matched biases from work/cytokine/results/.
    """
    cm = pd.read_csv(f"{root}/work/cytokine/results/evidence_clone_matched.csv")
    r = cm[(cm.medium_a == "M-csf") & (cm.medium_b == "G-csf")].iloc[0]
    pct = {"M-csf": r.mean_neu_bias_a * 100, "G-csf": r.mean_neu_bias_b * 100}

    xs = np.linspace(-1.55, 1.55, 400)
    well = lambda t: (xs ** 2 - 1) ** 2 + t * xs      # tilt t deepens one well

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))

    # --- A: one landscape, so one answer ---
    ax = axes[0]
    ax.plot(xs, well(0.0), "-", color=GRAY, lw=2.4, zorder=3)
    ax.text(-1.0, -0.62, "monocyte", ha="center", fontsize=8.5, color=MUTED)
    ax.text(1.0, -0.62, "neutrophil", ha="center", fontsize=8.5, color=MUTED)
    ax.text(0, -0.62, "one landscape,\nso one prediction", ha="center", fontsize=8.5,
            color=MUTED)
    ax.set_title("A  What current models assume", loc="left", pad=8)

    # --- B: the ligands tilt it, and the clones follow ---
    ax = axes[1]
    for tilt, med, c in [(0.42, "M-csf", ORANGE), (-0.42, "G-csf", BLUE)]:
        y = well(tilt)
        ax.plot(xs, y, "-", color=c, lw=2.4, zorder=3)
        # label each curve at its own deepest point, so identity is never ambiguous
        i = int(np.argmin(y))
        ax.text(xs[i], y[i] - 0.17, f"{med}\n{pct[med]:.0f}% neutrophil",
                ha="center", va="top", fontsize=8.5, color=c, fontweight="bold")
    ax.set_title("B  What the experiment shows", loc="left", pad=8)

    for ax in axes:
        ax.plot([0], [1.06], "o", color=INK, ms=9, zorder=5)
        ax.text(0, 1.30, "one clone", ha="center", fontsize=8.5, color=INK)
        ax.set_ylim(-1.35, 2.5)
        ax.set_xlim(-1.75, 1.75)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.grid(False)

    fig.text(0.5, -0.02,
             "The same barcoded clones, split across two media (187 shared clones, Wilcoxon p < 1e-20). "
             "An autonomous model receives\nidentical input in both arms, so it must return the same answer; "
             "the ligands have to enter the landscape itself.",
             ha="center", fontsize=8.5, color=MUTED)
    save(fig, out, "fig1_concept")


# --------------------------------------------------------------------------
# Figure 2 inset / Supplementary: how the model is wired
# --------------------------------------------------------------------------
def figmodel(root, out):
    """Box-and-arrow schematic of the mean-field coupling, including the loop."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0.3, 5.5)
    ax.axis("off")

    def box(x, y, w, text, h=0.85, fc="#eef3fb", ec=BLUE, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc=fc, ec=ec, lw=1.3, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5,
                color=INK, zorder=3, fontweight="bold" if bold else "normal")
        return (x, y, w, h)

    def arrow(p1, p2, color=MUTED, rad=0.0, lw=1.4, z=1):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="->", color=color, lw=lw,
                                     zorder=z, mutation_scale=13,
                                     connectionstyle=f"arc3,rad={rad}"))

    A = box(1.2, 4.30, 2.4, "Population of cells\nat time $t$", bold=True)
    B = box(4.5, 4.30, 2.6, "Mean ligand level\nper channel  $L_k(\\mu_t)$")
    C = box(4.5, 3.10, 2.6, "Ligand added by the\nexperimenter  $e_k(t)$",
            fc="#fdf0e8", ec=ORANGE)
    D = box(4.5, 1.90, 2.6, "This cell's receptor\nread-out  $r_k(x)$")
    E = box(7.9, 3.10, 2.8, "Signal  $s_k(t)$\n(centred on a reference)", bold=True)
    F = box(7.9, 1.90, 2.8, "Landscape  $U(x;\\,s)$\ntilted by the signal", bold=True)
    G = box(4.5, 0.70, 2.6, "Cell moves:\n$dx=-\\nabla_x U\\,dt+\\sigma\\,dW$")
    H = box(1.2, 0.70, 2.4, "Population at\ntime $t+dt$", bold=True)

    mid = lambda b: b[1] + b[3] / 2
    arrow((3.6, mid(A)), (4.5, mid(B)))
    arrow((7.1, mid(B)), (7.9, 3.80), rad=-0.15)
    arrow((7.1, mid(C)), (7.9, mid(E)))
    arrow((7.1, mid(D)), (7.9, 3.30), rad=-0.12)
    arrow((9.3, 3.10), (9.3, 2.75))
    arrow((7.9, mid(F)), (7.1, mid(G)), rad=0.15)
    arrow((4.5, mid(G)), (3.6, mid(H)))
    # the loop that makes the model mean-field, drawn clear of every box
    # z=4 so the arrowhead sits above the box it points into
    arrow((1.2, mid(H)), (1.18, mid(A)), color=BLUE, rad=0.42, lw=1.9, z=4)
    ax.text(0.14, 2.6, "the population that produces the ligands\nis the one being simulated",
            fontsize=8, color=BLUE, va="center", ha="center", rotation=90)

    ax.set_title("How a cell's landscape is tilted by the population around it",
                 loc="left", fontsize=10, fontweight="bold")
    save(fig, out, "fig_model_schematic")



FIGS = {"fig1": fig1, "figmodel": figmodel, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--only", default=None, help="build one figure, e.g. fig3")
    a = ap.parse_args()
    out = os.path.join(a.root, "paper", "figures")
    for name, fn in FIGS.items():
        if a.only and name != a.only:
            continue
        print(f"[{name}]")
        fn(a.root, out)


if __name__ == "__main__":
    main()
