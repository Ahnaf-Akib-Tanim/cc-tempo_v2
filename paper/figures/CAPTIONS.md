# Figure captions (draft)

Numbering follows `paper/response_to_reviewers_draft.md`. All figures are built by
`scripts/13_make_figures.py` directly from the CSVs under `work/*/results/`; re-running
the script after new results regenerates them. PNG (300 dpi) and PDF (vector) of each.

---

### Figure 1 — Why an autonomous landscape cannot work (`fig1_concept`)

A schematic, but not a free-hand one: the percentages are the measured clone-matched biases.

**A.** Current models learn one potential landscape as a function of a cell's own state. A clone sitting
on the ridge has one landscape, so the model has one prediction.

**B.** The experiment gives the same clones two different outcomes: 22% neutrophil bias in M-csf and 41%
in G-csf (187 shared clones, Wilcoxon p < 1e-20). The ligands must therefore enter the landscape itself.
Curve colour identifies the medium and each curve is labelled at its own minimum, so the pairing of
medium to outcome cannot be misread.

*Note:* the double-well potential is illustrative. It is not the fitted landscape, and the figure should
not be read as showing real geometry.

---

### Model schematic (`fig_model_schematic`)

How the coupling is wired, for the Methods or as Figure 2A. The population's mean ligand level per
channel, any ligand added by the experimenter, and the individual cell's receptor read-out combine into
a signal, which tilts the landscape; the cell's motion then updates the population. The blue arrow on
the left is the loop that makes the model mean-field: the population producing the ligands is the same
population being simulated. Setting the signal to zero recovers an autonomous model exactly, which is
what the `ctrl_off` ablation does.

---

### Figure 2 — Ligands redirect clonal fate (`fig2_ligands_redirect_fate`)

**A.** Barcoded progenitor clones from Weinreb et al. (2020) were split across culture media
differing only in the cytokines supplied. Each row is one medium compared against M-csf, using
only clones present in both (n given per row). The same clones reach markedly different
neutrophil fate bias depending on the ligands they receive (all pairs Wilcoxon p < 0.001).
Colour is fixed: orange is always M-csf, blue always the medium it is compared against.

**B.** Day-6 composition by medium, as a percentage of cells. M-csf yields 91% monocytes;
G-csf 46% neutrophils; Epo 57% erythroid. Cell types with a maximum fraction below 2% across
all media are omitted. SCF has no day-6 sample and is absent from this panel.

*Caveat to state in the text:* these are the experimental data, not model output. They
motivate the model; they are not evidence for it.

---

### Figure 3 — Controlled ground truth (`fig3_synthetic_ground_truth`)

A simulated system in which the ligand–receptor feedback is known by construction. Three seeds
per model; the blue band in A and B spans the three seeds.

**A.** With feedback present (β = 1.5), the exogenous ligand dose moves the true outcome from
0.455 to 0.127 to 0.032. CC-Tempo tracks it (0.433 / 0.056 / 0.027; mean absolute error 0.037).
PRESCIENT, the signal-off control and the local-signal variant each predict a single value at
every dose (spread 0.000; MAE 0.144 / 0.144 / 0.150) — they cannot represent a dose response at
all, so this is a structural failure rather than a numerical one.

**B.** The null. With feedback removed (β = 0) the true outcome is 0.506 at every dose and does
not move; CC-Tempo likewise predicts 0.584 / 0.582 / 0.580 (spread 0.004). The constant offset
from the true value is a level bias, not a spurious dose response.

**C.** Effect of removing one ligand–receptor channel, mean ± s.e. At β = 0 the true channel's
effect is 0.009, the smallest of the six channels and ranked last in 6 of 6 runs: no false
positive. At β = 1.5 the true channel's effect (0.835) is 2.8× the decoy mean (0.301).

*Caveat that must appear in the text, as panel C cannot show it:* the 2.8× separation is a mean
over runs. The true channel's mean rank is 3.5 of 6, so decoys frequently outrank it in any
single run, and the receptor-shuffled control separates comparably (0.785 vs 0.309). The true
channel is therefore **detectable on average but not identifiable per run**.

---

### Figure 4 — Capacity-controlled comparison on real data (`fig4_capacity_controls`)

Change in clonal fate-bias correlation against PRESCIENT on the Weinreb benchmark, with 95%
paired-bootstrap confidence intervals over 1,461 held-out progenitors. n is the number of seeds.
CC-Tempo v2 improves on PRESCIENT by +0.031 [0.015, 0.046].

The figure is drawn so the negative result is visible rather than buried: the random-gene
control (+0.029) is statistically indistinguishable from the real ligand–receptor prior, and
its interval overlaps ours almost entirely. Cutting the receptor-gradient path ("signal pathway
cut") costs far more than switching the signal off, which is the dissociation Figure 5 develops.

*Caveat:* seed counts are unequal (2 to 10). The two headline rows carry 10 seeds each; rows
with n = 2 should be read as provisional.

---

### Figure 5 — The two yardsticks disagree (`fig5_endpoint_conflict`)

The same four models ranked two ways: by clonal fate-bias correlation (left) and by Wasserstein-1
distance to the held-out day-4 population (right). The ordering reverses. The variant with the
receptor-gradient path cut is worst at predicting fate and best at matching the raw distribution;
CC-Tempo v2 is the reverse.

Every competing method in this literature is evaluated by the right-hand measure alone. On that
measure the model with its mechanism removed would be declared the winner. We can see the
conflict only because the lineage barcodes give us the true outcomes.

---

### Figure 6 — Neural tube (`fig6_neural_tube`)

Wasserstein-1 distance to the real population at each sampled time point, sci-FATE2 neural-tube
differentiation under SAG (Maizels et al., GSE236512). CC-Tempo v2 is closest at 7 of the 9 time
points; at day 3.2 the receptor-shuffled control and at day 6 the random-gene control are
marginally closer. The two controls are drawn in grey under one legend entry.

*Caveat:* single seed per model on this dataset. Time points are unevenly spaced because the
sampling is; the axis shows real time, not an index.
