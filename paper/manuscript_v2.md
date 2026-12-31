# A mean-field model of cellular dynamics: population coupling improves fate prediction, but ligand–receptor identity is not identifiable from unperturbed time courses

S. S. R. Jony¹, M. S. Rahman¹, M. A. H. Samee²

¹ Department of Computer Science and Engineering, Bangladesh University of Engineering and Technology
² Department of Integrative Physiology, Baylor College of Medicine

---

> **Draft status (2026-12-21).** This is a complete rewrite of the submitted manuscript, following
> *Option A* of the framing decision: the claim is that population-level coupling improves prediction
> and that the responsible channel is **not identifiable** from unperturbed data. The title, abstract and
> Results order all change accordingly. **This framing is not yet agreed by all authors.** If the authors
> prefer *Option B* (retain the channel-identification claim, restricted to the cytokine data where the
> ligands are known because they were added by the experimenter), Results §3 and §5 and the Discussion
> need rewriting; §1, §2, §4, §6 and Methods are unaffected.
>
> Numbers are drawn from `results/RESULTS_REPORT.md` and `work/*/results/`. Figures are built by
> `scripts/13_make_figures.py`; captions are in `paper/figures/CAPTIONS.md`.

---

## Abstract

Models of cellular differentiation from single-cell time courses — optimal-transport methods,
drift–diffusion models and flow matching — share an assumption: that each cell moves through gene
expression space independently of the others. Cells in a tissue do not. They secrete ligands that bind
receptors on their neighbours, and in culture the ligands supplied by the experimenter change what the
same clone becomes. We introduce CC-Tempo v2, a mean-field model in which the potential landscape
governing each cell is tilted by the ligand field produced by the whole population, so a cell's motion
depends on the state of the population through a self-consistent coupling.

On lineage-traced haematopoiesis (Weinreb et al., 2020), the coupled model predicts clonal fate bias
better than the standard autonomous baseline (correlation 0.501 ± 0.003 vs 0.475 ± 0.015 over ten seeds;
paired-bootstrap ΔPCC +0.031, 95% CI [0.015, 0.046], Holm-adjusted p = 0.012). On cytokine-perturbed
cultures the coupled model predicts the direction of fate shifts between media (r = 0.78 across ten medium
pairs, correct sign in 9 of 10), though it overstates their magnitude about four-fold; the autonomous
baseline predicts essentially no shift at all (r = 0.06, mean predicted shift 0.002 against 0.080
observed). In a simulated system with known feedback, only coupled models
track the ligand dose (mean absolute error 0.037 vs 0.144), and no model reports an effect when the
feedback is removed.

The gain is real but its source is not what we expected. Capacity-matched controls — the same
architecture driven by randomly chosen genes, or by ligand–receptor pairs re-matched at random — recover
nearly all of it (random genes: ΔPCC +0.029, CI overlapping ours). In the simulated system, where the
true channel is known, it is distinguishable from decoys on average (2.8-fold) but ranks only 3.5 of 6 in
any single run. We therefore report a negative result alongside the positive one: **population-level
coupling is a genuine and measurable improvement, and the identity of the responsible ligand–receptor
channel is not recoverable from unperturbed time courses.** Separately, we show that a variant with the
mechanism deliberately removed fits the raw distributions *better* while predicting fate markedly worse,
which means the distributional metrics used throughout this literature would select the wrong model.

---

## 1. Introduction

Waddington's landscape remains the dominant picture of differentiation: a cell rolls downhill through a
potential whose valleys are stable cell types. The picture has recently been made quantitative: Cislo et
al. (PNAS, 2025) infer a landscape directly from data with careful attention to when such an object is
well defined. In parallel, a family of methods has learned cellular dynamics from time courses of
single-cell RNA sequencing: Waddington-OT (Schiebinger et al., 2019) couples consecutive snapshots by
optimal transport; PRESCIENT (Yeo et al., 2021) fits a drift–diffusion process whose drift is the
gradient of a learned potential; TIGON and DeepRUOT add unbalanced transport so that cells may divide and
die; flow-matching methods learn the velocity field directly.

Every one of these treats a cell as autonomous. The learned potential is a function of a cell's own
expression state and of time, and nothing else. Two cells at the same point in gene expression space are
given the same drift regardless of what surrounds them.

This is not how differentiation works. Erythroblasts mature in islands around a central macrophage that
supplies them with iron and signals; haematopoietic progenitors are steered toward neutrophil or monocyte
fate by G-CSF and M-CSF; in the neural tube, Sonic hedgehog from the floor plate sets positional identity
across a field of progenitors. In each case the signal that determines fate originates in *other cells*.
The effect is indirect and population-level: a cell's environment is a function of the states of all the
other cells, and it changes as they differentiate.

The cleanest demonstration is experimental. Weinreb et al. (2020) barcoded haematopoietic progenitors and
split sibling cells across culture media differing only in the cytokines supplied. Sibling cells carrying
the same barcode — genetically identical, at the same starting state — reached systematically different
fates depending on the ligands they received (Figure 2A). Any model that maps expression state to drift
without reference to the ligand environment cannot reproduce this, because its input is identical in both
arms of the experiment.

**Gap.** No temporal model of cellular dynamics makes the landscape of a cell depend on the ligand field
produced by the population.

**Contributions.**

1. A mean-field (McKean–Vlasov) formulation in which the drift of each cell depends on its own state and
   on a population-level ligand field, computed self-consistently from the current population (§2,
   Methods).
2. A controlled demonstration, in a simulated system with known feedback, that coupled models track an
   exogenous ligand dose while autonomous models structurally cannot, and that the model reports no
   effect when the feedback is absent (§3, Figure 3).
3. A benchmark on lineage-traced haematopoiesis showing a reproducible improvement in clonal fate
   prediction over the standard baseline (§4, Figure 4).
4. Prediction of fate shifts between unseen culture conditions, including media held out of training
   (§5).
5. **A negative result we consider the paper's most useful contribution:** capacity-matched controls
   recover nearly all of the gain, and in simulation the true channel is not identifiable per run. We
   argue that channel identification requires perturbation, and that the field's reliance on
   distributional metrics conceals this (§6, Figure 5).

---

## 2. The model

We model each cell as a particle in a reduced expression space obeying

  dxᵢ = −∇ₓ U(xᵢ ; s(t)) dt + σ dWᵢ ,

where U is a potential landscape and s(t) is a vector of signal levels, one per ligand–receptor channel.
The departure from prior work is that s(t) is not a free function of time: it is computed from the
population itself,

  s_k(t) = g_k · ( α L_k(μ_t) + e_k(t) − L_k^ref ) · r_k(xᵢ) / c_k ,

where L_k(μ_t) is the mean ligand expression for channel k over the current population μ_t, e_k(t) is any
ligand added by the experimenter, L_k^ref is a reference level, r_k(xᵢ) is the receptor read-out of the
individual cell, g_k is a learned gate and c_k a scale. Because μ_t is the law of the process itself, the
dynamics are of McKean–Vlasov type: the drift of one cell depends on the distribution of all of them.

Two consequences follow immediately and both are tested below. First, a cell's trajectory depends on the
company it keeps, so the same starting state can reach different fates in different populations. Second,
an added ligand enters through e_k(t) and shifts the landscape without any retraining, so the model can be
asked what happens in a culture condition it has never seen.

The landscape is parameterised as U(x; s) = Φ(x) + U_c(x; s), with Φ a learned autonomous potential and

  U_c(x; s) = wᵀ[ h(x) ⊙ (1 + tanh(Γs)) + Bs ] + sᵀAx ,

combining a feature-wise modulation (FiLM) with a linear tilt. Setting s ≡ 0 recovers an autonomous
model of the PRESCIENT family exactly, which makes the control in §4 a strict ablation rather than a
different model. The channel set comes from a LIANA consensus prior over seven published
ligand–receptor-inference methods (128 pairs, 68 ligand families); §4 shows results are insensitive to
which method supplies it.

Centring on L_k^ref matters. In an earlier version signals entered uncentred, which allowed a channel
whose level barely changed to act as a disguised copy of the cell's own state rather than as a message
from other cells; decoy channels then showed large apparent effects. Centring removed this (§3).

---

## 3. Controlled ground truth: coupled models follow the dose; autonomous models cannot

Real data cannot tell us whether a model has recovered a communication mechanism, because the mechanism
is unknown. We therefore built a simulated system — a heteroclinic flip with an explicit
ligand–receptor feedback of strength β, one true channel and five decoys — where the answer is known by
construction (Figure 3; three seeds per model).

**Coupled models track the ligand dose.** With feedback present (β = 1.5), adding exogenous ligand moves
the true fraction reaching fate A from 0.455 to 0.127 to 0.032. CC-Tempo follows it closely (0.433,
0.056, 0.027; mean absolute error 0.037). PRESCIENT, the signal-off ablation and a local-signal variant
each predict a *single value at every dose* (spread 0.000; MAE 0.144, 0.144, 0.150). This is worth
stating precisely: they do not predict the dose response badly, they have no mechanism by which to
represent one. The four-fold error gap understates a structural difference (Figure 3A).

**The null is clean.** With feedback removed (β = 0) the true outcome is 0.506 at every dose. CC-Tempo
predicts 0.584, 0.582, 0.580, a spread of 0.004, i.e. flat (Figure 3B). The constant offset is a level
bias, not a spurious dose response. Knocking out the true channel changes fate bias by 0.009, the
*smallest* of the six channels and ranked last in 6 of 6 runs (Figure 3C). The model does not invent a
communication effect where none exists.

**The true channel separates from decoys on average, but is not identifiable per run.** With feedback
present, knocking out the true channel has a mean absolute effect of 0.835 against 0.301 for the five
decoys — a 2.8-fold separation, and evidence that the decoy pathology of the earlier formulation is
fixed. But that is a mean over runs. The true channel's mean rank is 3.5 of 6, so decoys frequently
outrank it in any individual run; and the receptor-shuffled control separates comparably (0.785 vs
0.309), indicating that the separation is carried by the dose structure of the data rather than by the
model having learned which channel is which. We return to this in §6.

---

## 4. Communication improves fate prediction in haematopoiesis, and so does a random gene list

We next benchmarked on the Weinreb et al. (2020) in-vitro haematopoiesis data (131,000 cells; 1,461
held-out barcoded progenitors with known clonal outcomes), predicting clonal fate bias by Monte Carlo
simulation from each progenitor.

**The coupled model improves on the autonomous baseline.** Over ten seeds each, CC-Tempo v2 reaches a
fate-bias correlation of 0.5007 ± 0.0031 against PRESCIENT's 0.4746 ± 0.0150 (Cliff's δ = 1.00,
Mann–Whitney Holm-adjusted p = 0.0055). A progenitor-level paired bootstrap gives ΔPCC = +0.0305,
95% CI [0.0153, 0.0462], Holm-adjusted p = 0.012 (Figure 4). Switching the signal off within the same
architecture costs more than the difference to PRESCIENT (ΔPCC vs signal-off +0.039), confirming the
comparison is an ablation of the mechanism rather than of model capacity.

We note that an earlier formulation of CC-Tempo (v1), in which communication entered as an additive term
U = net(x) + cc(y), scores 0.4558 ± 0.0144, *below* the baseline it was reported to beat. The reason is
structural: because the two terms are additive, ∇ₓU is independent of the communication term entirely,
so communication could not influence the dynamics. We report this as a correction.

**The gain does not come from the biology of specific molecules.** Three capacity-matched controls use
the identical architecture, trained identically, differing only in what drives the signal channels. The
result is unambiguous (Figure 4):

| Model | Fate-bias PCC | ΔPCC vs PRESCIENT | 95% CI |
|---|---|---|---|
| Control: random genes | 0.5045 ± 0.0061 (n=2) | +0.0293 | [0.0151, 0.0442] |
| **CC-Tempo v2** | **0.5007 ± 0.0031 (n=10)** | **+0.0305** | **[0.0153, 0.0462]** |
| Control: shuffled receptors | 0.4820 ± 0.0128 (n=5) | +0.0138 | [−0.0019, 0.0300] |
| PRESCIENT | 0.4746 ± 0.0150 (n=10) | — | — |
| Control: signal off | 0.4685 ± 0.0155 (n=3) | −0.0089 | [−0.0146, −0.0032] |
| CC-Tempo v1 | 0.4558 ± 0.0144 (n=3) | −0.0208 | [−0.0282, −0.0137] |

Replacing the curated ligand–receptor genes with randomly chosen genes costs nothing measurable. What the
architecture exploits is the presence of a population-level, time-varying covariate, not the identity of
the molecules supplying it. Any paper reporting the top row without the second would be reporting a
biological discovery that its own control contradicts.

**Other baselines.** Waddington-OT reaches 0.491 ± 0.007 and the flow-matching baselines considerably
less (OT-CFM 0.275 ± 0.030; OT-CFM-SDE 0.310 ± 0.012). The official PRESCIENT package (v0.1.0), trained on
our data and scored through the same pipeline, reaches 0.375 ± 0.014 — a full 0.100 below our
re-implementation of the same method. We report both, and in the Discussion we take the position that this
makes our autonomous baseline a PRESCIENT-*style* model rather than PRESCIENT, and our headline comparison
correspondingly conservative. Waddington-OT is thus the strongest competitor here,
only 0.010 behind our model, and a reader who knows the 0.150 reported for it by Yeo et al. (2021) should
not expect that figure to reproduce: that number comes from a different evaluation split, and our absolute
scores are not comparable with published ones for reasons we set out in the Discussion. We do not read the
flow-matching numbers as a verdict on those methods: they are designed for distributional transport, not
clonal fate prediction, and §6 shows the two objectives can actively disagree.

**Robustness to the inference method.** One reviewer predicted that different ligand–receptor inference
methods would give different results. They do not. Priors from CellChat, CellPhoneDB and NATMI share only
about half their pairs with the consensus (Jaccard 0.33–0.35), yet score 0.4859, 0.4884 and 0.4887, a
spread of 0.003, an order of magnitude smaller than the effect being measured. This is consistent with
the controls: if the identity of the pairs does not matter, the method that selects them cannot either.

---

## 5. Predicting fate shifts in unseen culture conditions

The cytokine-perturbation arm of Weinreb et al. (65,000 cells across five media) provides a direct test
of the mechanism's purpose: given a culture condition, can the model predict how fates shift?

**The experimental effect is large.** Clones split across media reach markedly different fates: mean
neutrophil bias 0.223 in M-CSF vs 0.411 in G-CSF across 187 shared clones (Wilcoxon p = 1.1 × 10⁻²¹), and
0.208 vs 0.334 for M-CSF vs the full cocktail (171 clones, p = 1.4 × 10⁻¹⁵). Day-6 composition runs from
91% monocytes in M-CSF to 46% neutrophils in G-CSF and 57% erythroid cells in EPO (Figure 2).

**The coupled model predicts these shifts; the autonomous model predicts none.** Across the ten medium
pairs, the correlation between predicted and observed shift is r = 0.78 for CC-Tempo v2 and the direction
is right in 9 of 10. The *magnitude* is not: the model's mean absolute predicted shift is 0.308 against an
observed 0.080, roughly four times too large. The model therefore orders and signs the medium effects
well while systematically overstating them, and we report it as a calibration failure rather than
burying it in the correlation. PRESCIENT reaches r = 0.06 with a mean predicted shift of 0.002 against
an observed 0.080. That is a structural zero rather than a poor estimate, exactly as in the
simulated system.

**Held-out media.** Retraining with one medium entirely removed and then predicting it, CC-Tempo retains
r = 0.58 (EPO held out) and r = 0.73 (G-CSF held out), while PRESCIENT under the same protocol is
uninformative (r = −0.06 and −0.31). Holding out M-CSF degrades CC-Tempo to r = 0.06; M-CSF is the most
distinctive medium (91% monocytes) and removing it evidently removes the information needed to place it.
We report this failure rather than the average of the three.

**And again, the controls.** The random-gene and shuffled-receptor controls reach r = 0.74 and r = 0.72
on the same task. The ability to respond to a changing population-level covariate is what carries the
result.

---

## 6. What the model attributes, and why those attributions are hypotheses

Because the model is mechanistic in form, it supports in-silico experiments. We report these as the
model's attributions — hypotheses for experimental test — and not as established causal claims, for
reasons §3 and §4 make unavoidable.

**Sender lineages.** Silencing ligand production by each lineage in turn gives one dominant source:
silencing monocyte senders shifts mean fate bias by −0.331, while every other lineage shifts it by at
most 0.006. Given the medium composition this is biologically plausible, but it is also the lineage with
by far the most cells, and we cannot presently separate the two explanations.

**Temporal windows.** Restricting a channel family to a time window locates when it acts: for the TNF
family, blocking days 2–6 changes fate bias by −0.509, days 2–4 by −0.418 and days 4–6 by −0.311,
implying the earlier window carries more of the effect.

**Landscape geometry.** Sweeping the coupling strength α reorganises the landscape: undifferentiated
basin mass falls from 0.76 at α = 0 to zero at α ≥ 1, with monocyte and neutrophil basins appearing. We
describe this as a reorganisation rather than a bifurcation with a definite attractor count; our attractor
counts are not stable across α (6, 6, 5, 18, 7), and the value at α = 1 is a numerical artefact of basin
detection that we do not interpret.

**Neural tube.** On sci-FATE2 neural-tube differentiation (Maizels et al., GSE236512; 45,000 cells),
CC-Tempo is closest to the real population at 7 of 9 time points (Figure 6); the two it loses are
marginal and go to controls. Composition entropy falls from 23.5 to 6.1 bits as progenitor basins empty
after day 4 and neuron mass grows from 0.20 to 0.36. We had hypothesised that late p3→floor-plate drift
was driven by endogenous Hedgehog; knocking out the endogenous Shh channels does not support it. The
largest change at any day is 0.434 → 0.390 (day 8) and the sign flips at day 7. The drift comes from the
drift field, not from population Hedgehog signalling. We report the hypothesis and its failure.

**The two yardsticks disagree, and the field uses the wrong one.** Our most consequential observation
is an endpoint conflict (Figure 5). A variant with the receptor-gradient path cut — so that the
population signal can no longer steer a cell — is markedly *worse* at predicting fate (PCC 0.382 ± 0.039,
against 0.501) and yet *better* at matching the held-out day-4 distribution (Wasserstein-1 6.944 against
7.033). It is not undertrained: both runs completed all epochs and reached the best validation loss of
any model we trained (35.68 and 36.37, against 36.47 and 36.89 for CC-Tempo v2 and 37.28 for PRESCIENT),
with near-identical gate activations.

Every competing method in this literature is evaluated by distributional distance alone. On that measure,
the model with its mechanism removed would be declared the winner. We can see the conflict only because
lineage barcodes give us ground-truth outcomes to check against. We suggest this is a general problem
with the field's evaluation protocol rather than a quirk of our model.

---

## 7. Discussion

**What we can claim.** Making a cell's landscape depend on the population's ligand field produces a
reproducible improvement in clonal fate prediction (+0.031 PCC, Holm p = 0.012 over ten seeds), lets a
model predict fate shifts in culture conditions it was not trained on (r = 0.78; r = 0.58–0.73 for held-
out media), and recovers a dose response that autonomous models cannot represent at all. The improvement
is roughly twelve times the 0.31% gain CytoBridge reports for adding communication, though raw numbers are
not comparable across papers with different representations.

**What we cannot claim, and why it matters.** We cannot claim that the model identifies which
ligand–receptor channels drive differentiation. The controls settle it: a random gene list does as well as
the curated prior, the inference method is irrelevant, and in simulation the true channel is not
identifiable per run. We think the reason is structural rather than a limitation of our implementation.
In an unperturbed time course, every quantity that varies smoothly with population composition is
collinear with every other. The model benefits from having *some* population-level covariate, and no
amount of additional training data separates one such covariate from another, because the data contain no
contrast that distinguishes them. Identification requires perturbation: actively changing one
channel and observing the consequence, which means new experiments rather than better
inference. Our cytokine results
are the exception that proves the rule: there the ligands are known because the experimenter added them,
and there the model does respond correctly.

This reframes what a communication-aware model is *for*. It is not an instrument for reading mechanism
off observational data. It is a better forward model — one that can be asked counterfactual questions
about culture conditions — and a design tool for choosing which perturbation to run next.

**Honest comparison to concurrent work.** Communication-aware dynamics ceased to be novel during 2025:
CytoBridge, scIMF and Meta Flow Matching all couple cells to the population, and all report improvements.
None reports a control in which the communication channels are replaced by random genes, and none has
lineage ground truth against which to check fate prediction. We ran both checks. The size of our effect
is far larger than theirs; the interpretation we can defend is weaker than theirs. We believe both
differences stem from the same source — running the controls — and that the second is the more useful
contribution.

**Limitations.** The mean-field assumption treats the culture as well-mixed and has no spatial structure;
it is appropriate for liquid culture but not for tissue, where the erythroblastic-island example that
motivates this work actually occurs. Ligand mRNA is a poor proxy for secreted, processed, active protein.
Perturbations act in a PCA subspace, which limits the resolution of single-gene manipulations. Birth and
death rates are estimated in advance from marker-gene scores rather than learned jointly, as CytoBridge
and TIGON do; learning them would require a second network and a new objective, and we do not expect it to
change the identifiability conclusion. That estimate is not as stable as we first assumed: replacing the
mean z-score with the control-gene-corrected module score of Seurat and scanpy leaves the cell-cycle
component almost unchanged (r = 0.90) but moves the apoptosis component substantially (r = 0.48), so the
net growth rate agrees only at r = 0.85. The apoptosis genes are lower-expressed and spread more widely
across expression bins, which is where control correction matters most. We report the comparison rather
than claim the choice is immaterial, and a model retrained on the corrected rates would be needed to show
that the fate results themselves are unaffected. Several comparisons rest on two seeds and should be treated as
provisional.

Finally, our absolute scores are not comparable with published ones, and the reason is mostly our own
implementations rather than the benchmark. To separate the two we ran the official PRESCIENT package
(v0.1.0) on our data and scored it through our own fate pipeline, so that only the model differs:

| | fate-bias PCC | AUROC |
|---|---|---|
| PRESCIENT as published, on Weinreb's held-out clone split | 0.347 ± 0.029 | 0.692 |
| PRESCIENT, official package, on our benchmark | 0.375 ± 0.014 | 0.731 ± 0.021 |
| PRESCIENT-style baseline, our re-implementation, our benchmark | 0.475 ± 0.015 | 0.802 |
| Yeo et al.'s upper bound from the smoothed held-out clonal data | 0.487 | 0.771 |

Running the published code on our progenitor set moves PCC by only 0.028 and AUROC by 0.039, so the easier
benchmark accounts for a small part of the difference. The remaining 0.100 in PCC lies between the official
package and our re-implementation of it, on identical data with an identical evaluation. Our re-implementation
follows PRESCIENT's potential-gradient architecture and training loop but differs in gene selection, the
proliferation estimate, the Sinkhorn solver and the use of best-validation selection, and one or more of
those makes it a stronger model than the original. We therefore call it a PRESCIENT-style baseline rather
than PRESCIENT, and report the official package alongside it.

Two consequences follow, and both cut against us. First, the AUROC argument is weaker than it looks: the
official package on our benchmark (0.731) stays below the 0.771 that Yeo et al. derive from the clonal data,
and only our own implementations exceed it, so that ceiling does not by itself prove the protocols measure
different things. Second, the headline comparison is against a baseline stronger than published PRESCIENT,
which makes it more conservative, not less. We make no claim against any published number. Every comparison
in this paper is within a single pipeline, in which Waddington-OT scores 0.491 and our model 0.501 — a
margin of 0.010, far smaller than a reader would infer from the 0.150 published for WOT.

**Outlook.** The natural extensions are a spatial neighbourhood field in place of the mean field, and
optimal control, using the trained model to choose a sequence of media that maximises yield of a target
fate. The second is the application where a forward model that cannot identify mechanism is nevertheless
useful.

---

## 8. Methods

**Data and preprocessing.** Weinreb et al. (2020) in-vitro haematopoiesis (131,000 cells, days 2/4/6,
1,461 barcoded progenitors with clonal outcomes) and its cytokine-perturbation arm (65,000 cells, five
media). Maizels et al. sci-FATE2 neural tube (GSE236512, 45,000 cells). Processing with Scanpy:
normalisation, log1p, highly variable gene selection, PCA to 50 components; the model operates in the PCA
subspace and all distances are computed there.

**Communication prior.** LIANA consensus over seven inference methods, yielding 128 ligand–receptor pairs
in 68 ligand families, computed per time point. Where a time point contains a single annotated cell type,
subclusters are used so that sender and receiver groups exist. Per-method priors (CellChat, CellPhoneDB,
NATMI) were retained for the robustness analysis in §4.

**Model and derivation.** The Langevin dynamics, the corresponding Fokker–Planck equation and the
mean-field limit are derived in Supplementary Note 1 (`docs/DERIVATIONS.md` §1–2). Landscape
parameterisation as in §2; hidden width 500 for Φ, 256 for the communication-conditioned term, softplus
activations, σ = 0.5, dt = 0.1. Two numerical safeguards were necessary and are reported because they
changed the result: a floor on the centred signal scale (0.25 × the reference field) and a soft bound on
signals at ±3 via tanh. Without them, channels whose level barely changed were divided by a near-zero
scale, so a small fluctuation became an enormous input that fed back and diverged; all five seeds of the
mean-field model failed to train. With them, all seeds complete and reach 0.500.

**Training.** Growth-weighted Sinkhorn divergence between simulated and observed populations at each
observed time (blur 0.1, scaling 0.7); Adam at learning rate 0.01, batch fraction 0.1 capped at 3,000
cells, gradient clipping 0.25, step decay 0.9 every 100 epochs, L1 penalty 0.001 on the gates, 1,500
epochs with checkpointing on held-out validation loss. Model selection is on held-out cells, never on the
fate-bias metric.

**Growth rates.** Birth and death rates are estimated a priori from mean z-scores over cell-cycle and
apoptosis gene sets, smoothed on a kNN graph by the diffusion recursion s⁽ᵏ⁺¹⁾ = (1−a)s⁽⁰⁾ + a A s⁽ᵏ⁾
(Supplementary Note 4; note this corrects Eq. 11 of the original submission), then mapped to rates by a
logistic.

**Evaluation.** Clonal fate bias by Monte Carlo simulation, 2,000 copies per progenitor against a
background population of 5,000 cells for the mean-field term, scored by Pearson correlation, AUROC and
mean absolute error against the observed clonal outcome. Distributional agreement by Wasserstein-1 and -2
(POT, exact `ot.emd2`), MMD, energy distance, composition L1/Jensen–Shannon and KL in bits. Statistics:
seed-level Mann–Whitney with Holm correction across all comparisons, and a progenitor-level paired
bootstrap (10,000 resamples) for ΔPCC confidence intervals, also Holm-corrected.

**In-silico experiments.** Channel and family knockouts use common random numbers across the paired
unperturbed and perturbed simulations (200 copies per progenitor), so the difference is not confounded by
sampling noise. Sender silencing zeroes one lineage's ligand contribution to the population field.
Temporal windows restrict a family to an interval. Transcription-factor activities are scored before and
after knockout. The communication bifurcation sweeps α and detects basins by the path-integral operator
adapted from Cislo et al. (Supplementary Notes 6–7).

**Controls.** `ctrl_off` sets s ≡ 0 (exact autonomous ablation); `ctrl_shuffled` re-pairs receptors to
ligands at random; `ctrl_random` replaces ligand–receptor genes with randomly chosen genes of matched
count; `v2_local` uses each cell's own ligand expression rather than the population's; `v2_mf_nogradR`
cuts the gradient path through the receptor read-out. All share the architecture, capacity, data and
training schedule of the full model.

**Baselines.** Our PRESCIENT-style re-implementation (ten seeds), Waddington-OT (three), OT-CFM (three)
and OT-CFM-SDE (three), and CC-Tempo v1 (three), each at their published settings. We additionally ran the
official PRESCIENT package v0.1.0 (three seeds, 2,500 epochs, two layers of 400 units, the settings its
paper reports), exporting our data to its format and scoring the trained model through our own fate
pipeline, so the only difference from our re-implementation is the model itself. Unlike that paper we
evaluate the final epoch rather than an ensemble of the last five saved epochs, which makes our figure for
it slightly noisier rather than better.

**Software and hardware.** PyTorch; training on Kaggle 2× Tesla T4. The full set of runs reported here is
approximately 30 GPU-hours. Code, configurations and the exact commands for each experiment stage are in
the repository; see Code Availability.

---

## 9. Supplementary material

**Notes.** (1) Langevin → Fokker–Planck → mean-field derivation. (2) Discretisation. (3) Birth/death
scores. (4) Corrected smoothing recursion. (5) Growth-weighted Sinkhorn loss. (6) Path-integral operator
adapted from Cislo et al. (7) Communication bifurcation analysis. (8) The v1 additive-potential issue and
why that formulation was abandoned.

**Tables.** Hyperparameters; per-seed results for all 47 runs; LIANA per-method pair overlap; gene and
transcription-factor lists; full knockout rankings (128 pairs, 68 families).

**Figures.** Per-method robustness; additional knockouts; growth-score robustness under control-gene
correction; application screenshots and user guide.

---

## Code and data availability

All code, configurations and analysis scripts: [GitHub URL, to be filled at release]. Archived release
with DOI: [Zenodo DOI, to be filled]. Interactive application: [Hugging Face Space URL, to be filled].
All datasets are previously published and publicly available: Weinreb et al. (2020) via GEO GSE140802;
Maizels et al. via GEO GSE236512.

## Author contributions

[To be completed by the authors.]

## Competing interests

The authors declare no competing interests.
