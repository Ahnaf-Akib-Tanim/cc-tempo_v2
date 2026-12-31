# Response to reviewers: DRAFT

**Status 2026-12-21:** numbers filled from `results/RESULTS_REPORT.md`, `work/weinreb/results/` and
`work/synthetic/results/` (stage `B0+B` re-run, completed 2026-12-21, retrained from scratch after the
signal-centring fix). Remaining `[[...]]` are URLs and the proofread, which need an account or a
booking. **Reviewer 1(c) is not yet answerable: see the note there.**

We thank the reviewers for their careful reading. Their comments led to a substantially revised model,
four datasets instead of one, five additional baselines, new evaluation indexes, a public software
package with a web tool, and a reorganised manuscript. Changes in the manuscript are marked in blue.

---

## Reviewer 1

**(a) Is there strong evidence that cell-cell communication contributes directly to cellular dynamics?**

We agree that this needs direct evidence, and we now provide it at three levels.

1. *Experimental, lineage-traced evidence (new Fig. 2A–C).* Weinreb et al. (2020) split barcoded clones
   across culture media that differ only in the cytokines (ligands) supplied. The *same* progenitor clones
   differ in fate depending on the ligands they receive. Neutrophil fate bias is 0.22 in M-CSF vs 0.41 in
   G-CSF (187 shared progenitors, Wilcoxon p < 1e-4), and 0.21 vs 0.33 for M-CSF vs the full cocktail
   (171 progenitors, p < 1e-4). Day-6 composition shifts from 91% monocytes (M-CSF) to 46% neutrophils
   (G-CSF) and 57% erythroid cells (EPO).
2. *Controlled ground truth (new Fig. 3).* In a simulated system with a known ligand-receptor feedback
   (beta = 1.5), the exogenous ligand dose shifts the true fate fraction from 0.455 to 0.127 to 0.032.
   Communication-unaware models cannot track it: PRESCIENT, our model with the signal switched off, and
   the local-signal variant each predict a single fixed value across all three doses (spread 0.000;
   mean absolute error 0.144, 0.144, 0.150). The mean-field model tracks it (predictions 0.433, 0.056,
   0.027; spread 0.406 against a true spread of 0.423; MAE 0.037) -- a four-fold reduction in error.

   The null test passes cleanly. With the feedback removed (beta = 0) the true fate fraction is 0.506
   at every dose; the mean-field model predicts 0.584, 0.582, 0.580 (spread 0.004), and knocking out the
   true channel changes fate bias by 0.009 -- the *smallest* of the six channels tested, ranking last in
   6 of 6 runs. The model reports no communication effect where there is none.

   With feedback present, knocking out the true channel has a mean absolute effect of 0.835 against
   0.301 for the five decoys, a 2.8-fold separation. We state this as a mean over runs and not as
   per-run identification: the true channel's mean rank is 3.5 of 6, so in any single run decoys
   frequently outrank it. The receptor-shuffled control shows the same separation (0.785 vs 0.309),
   which indicates the separation is carried by the dose structure of the data rather than by the model
   having learned which channel is which. This is consistent with the identifiability limit we report
   in response to point (c) below.
3. *Model-based, capacity-controlled evidence on real data (new Fig. 4).* CC-Tempo is compared with
   identical-capacity controls in which the signal is set to zero, receptors are re-paired at random, or
   the LR genes are replaced by random genes.

   | Comparison (fate-bias PCC) | ΔPCC | 95% CI | Holm-adj. p |
   |---|---|---|---|
   | CC-Tempo v2 vs PRESCIENT | +0.0305 | [0.0153, 0.0462] | 0.012 |
   | CC-Tempo v2 vs signal off | +0.0394 | [0.0223, 0.0571] | 0.012 |
   | CC-Tempo v2 vs shuffled receptors | +0.0167 | [0.0054, 0.0283] | 0.094 |
   | CC-Tempo v2 vs random genes | +0.0012 | [−0.0114, 0.0136] | 1.000 |

   CC-Tempo v2 reaches PCC 0.5007 ± 0.0031 and AUROC 0.818 over 10 seeds, against PRESCIENT
   0.4746 ± 0.0150 and AUROC 0.802 (seed-level Mann–Whitney, Holm-adjusted p = 0.0055; Cliff's δ = 1.00).
   We report the controls honestly: the gain over *signal off* and over PRESCIENT is robust, the gain over
   *shuffled receptors* does not survive correction, and there is no gain at all over *random genes*. We
   therefore no longer claim that the identity of the ligand–receptor pairs is what drives the improvement,
   and we have rewritten the Results and Discussion accordingly (see our answer to (c)).

We also link communication to transcription factors, as the reviewer suggests. Knocking out the top
ligand family (TNF, 9 pairs; Δfate-bias −0.082 ± 0.008) changes the activity of Twist2 (−0.086),
Kat5 (−0.080, t = −25.4), Tbpl1 (−0.074), Klf8 (−0.054) and Tlx1 (−0.062), and raises Crem (+0.029) and
Nr4a1 (+0.027), in the simulated descendants (new Fig. 5D),
i.e. communication acts upstream of the TF programmes that drive fate.

**(b) Communication acts indirectly (macrophage → erythroblast example). How can it improve inference of dynamics?**

This example sharpened our formulation. In the revised model (Methods, Eq. 2), a cell's landscape depends
on the ligand field produced by the *rest of the population*, which may be other lineages (e.g.
macrophages), times its own receptor expression. Communication between an erythroblast and its own
descendants plays no special role. Mathematically this is a mean-field (McKean–Vlasov) stochastic
differential equation: the senders change the receivers' landscape. We also added an in-silico experiment
that mirrors the reviewer's example: silencing the ligands produced by one lineage and measuring the change
in the fates of progenitors of other lineages (new Fig. 5B). The effects are small and concentrated in one
sender: silencing basophil-lineage ligands changes neutrophil/monocyte fate bias by +0.0056 ± 0.0026 and
raises the basophil fraction by 6.7 points, while silencing any other lineage changes fate bias by less than
0.002. We present this as a weak but directionally interpretable effect rather than a strong one.

We also re-examined the original implementation. In it, the communication potential was added to the
gene-expression potential, so it could not alter gene-expression trajectories. We now state this openly,
keep the original formulation as a baseline ("CC-Tempo v1"), and show that the coupled formulation is
required: CC-Tempo v1 reaches PCC 0.4558 ± 0.0144, below PRESCIENT, whereas v2 reaches 0.5007 ± 0.0031
(ΔPCC +0.0513, 95% CI [0.0327, 0.0708], Holm-adjusted p = 0.012). A further ablation that keeps the
mean-field signal but cuts the gradient path through the receptor term collapses to 0.3815 ± 0.0389, below
every other model, confirming that the coupling must enter the drift and not merely parameterise it.

**(c) A combined score cannot reflect specific LR functions; different CCC methods should have different effects.**

- The model now has one channel per ligand-receptor pair (128 pairs) with its own learned gate, initialised
  from a prior and penalised for sparsity. Effects are reported per pair and per ligand family
  (knockout scan, new Fig. 5A).
- We replaced CellChat with LIANA, which runs 7 methods on the same data (rank_aggregate, CellPhoneDB,
  CellChat, NATMI, Connectome, SingleCellSignalR, geometric mean). Their 128-pair selections differ
  substantially: Jaccard against the rank-aggregate selection is 0.33–0.35 (64–66 shared pairs).
- **The reviewer's prediction was that different CCC methods should give different effects. We tested it
  and they do not.** CC-Tempo trained on each selection gives PCC 0.4859 (CellChat), 0.4884 (CellPhoneDB)
  and 0.4887 (NATMI), a spread of 0.003, against 0.5007 for the rank aggregate. Combined with the random-gene
  control above, which is not beaten, we must conclude that **the identity of the ligand-receptor pairs is
  not identifiable from these snapshot data**, and we say so in the revised manuscript.
- *[Open for the authors: this reframes the paper's central claim from "communication-aware modelling
  recovers specific LR biology" to "population coupling improves fate prediction, while LR identity is not
  identifiable without perturbation". The remaining text of this response assumes that reframing. Agree the
  framing before this section is finalised.]*

**More datasets, methods and evaluation indexes.**
- Datasets: (i) mouse hematopoiesis in vitro (Weinreb 2020), (ii) cytokine perturbation with clones split
  across media (Weinreb 2020, Exp. 3), (iii) in vitro neural tube time course (Maizels et al. 2024; the
  system recently modelled by Cislo et al., PNAS 2025), (iv) a synthetic system with known communication.
- Methods: PRESCIENT, CC-Tempo v1, Waddington-OT, OT conditional flow matching (ODE and SDE)
  (the official PRESCIENT package has now been run, see the next point; CellRank 2 was not, and we state
  that as a limitation).
- Indexes: Pearson, Spearman, AUROC, AUPRC, MAE, RMSE, fate deviation; Wasserstein-2, MMD, energy distance;
  cell-type composition L1/JS; KL divergence in bits; held-out time point and held-out condition
  generalisation. Statistics: seed-level tests and a progenitor-level paired bootstrap, Holm-corrected.
- **We ran the official PRESCIENT package, and it changed our own account of why our numbers are high.**
  Our absolute scores sit above the published ones (our Waddington-OT reaches 0.491 where Yeo et al. report
  0.150; our PRESCIENT-style baseline reaches 0.475 where they report 0.347), and we first attributed this
  to the evaluation: we score on all 1,461 day-2 progenitors used by CC-Tempo v1, whereas Yeo et al. use
  Weinreb's held-out clone split and reuse Weinreb's precomputed WOT, PBA and FateID predictions. To test
  that, we trained the official package (v0.1.0) on our data and scored it through our own pipeline, so that
  only the model differs:

  | | fate-bias PCC | AUROC |
  |---|---|---|
  | PRESCIENT as published (their split) | 0.347 +/- 0.029 | 0.692 |
  | PRESCIENT official package, our benchmark | 0.375 +/- 0.014 | 0.731 +/- 0.021 |
  | our re-implementation, our benchmark | 0.475 +/- 0.015 | 0.802 |
  | Yeo et al.'s clonal-data upper bound | 0.487 | 0.771 |

  The benchmark accounts for only 0.028 of the difference; the remaining 0.100 lies between the official
  package and our re-implementation of it, on identical data with an identical evaluation. We have corrected
  the manuscript accordingly: the autonomous baseline is now described as PRESCIENT-*style* rather than
  PRESCIENT, the official package is reported alongside it, and we no longer argue from our models exceeding
  Yeo et al.'s 0.771 AUROC ceiling, because the official package on the same benchmark (0.731) does not. The
  practical consequence is that our headline comparison is against a baseline stronger than published
  PRESCIENT, which makes it conservative rather than flattering. We make no claim against any published
  figure; every comparison is within one pipeline, where Waddington-OT scores 0.491 against our 0.501, a
  margin of 0.010 (Discussion, "Limitations").

## Reviewer 2

1. *Results section reads like Methods.* The model description now sits in Methods. Results begin with the
   evidence and benchmark findings, and discussion has been moved to the Discussion.
2. *Derivation of Eqs. (1)–(2).* We added a derivation: overdamped Langevin dynamics → Fokker–Planck →
   Wasserstein gradient flow (Jordan–Kinderlehrer–Otto), and its mean-field extension for communication
   (Methods, "Model"; Supplementary Note 1).
3. *Δt in √(2σ²Δt).* We respectfully keep Δt inside the square root. Brownian increments over Δt have
   variance Δt, so the Euler–Maruyama noise term is σ√Δt·z = √(2DΔt)·z. With Δt outside, the noise variance
   would scale as Δt² and the scheme would not converge to the SDE. We added this explanation.
4. *Mean of z-scores for birth/death.* Z-scoring puts every gene on the same scale, so a few highly
   expressed genes cannot dominate. This is the standard module-score construction (Seurat
   AddModuleScore, scanpy score_genes) used by PRESCIENT. **The reviewer's concern was well founded
   and we report the comparison rather than assert robustness.** We implemented the control-gene
   corrected alternative (`cctempo.growth.control_corrected_score`: expression-matched control bins,
   as in scanpy `score_genes`) and compared it with the published scoring on the full Weinreb matrix
   (130,887 cells x 25,289 genes; three independent draws of control genes,
   `scripts/15_growth_control.py`, Supplementary Table S-G):

   | quantity | Pearson r between the two scorings |
   |---|---|
   | birth (cell-cycle) score, raw | 0.907 |
   | birth (cell-cycle) score, after kNN smoothing | 0.903 |
   | death (apoptosis) score, raw | 0.616 |
   | death (apoptosis) score, after kNN smoothing | 0.481 |
   | net growth rate (birth - death) | 0.850 |

   The two constructions agree closely on proliferation but **not** on apoptosis, and the net growth
   rate therefore differs more than we had assumed (mean absolute difference 0.192 on a range of
   -1.39 to 1.23; the per-cell Sinkhorn weights move by an L1 distance of 0.176). We attribute the
   difference to the apoptosis set being lower-expressed and spread more widely across expression
   bins than the cell-cycle set, which is exactly the regime where control correction bites. We make
   no claim that the choice is immaterial; §"Limitations" now states that the growth rates are
   estimated a priori and that the apoptosis component in particular is sensitive to how the module
   score is constructed.
5. *Eq. (11).* Corrected: s^(n+1) = (1−a)s^(0) + aAs^(n), with A the row-normalised kNN adjacency. It
   converges geometrically to (1−a)(I−aA)^(−1)s^(0) because the spectral radius of aA is a < 1. We added
   this statement.
6. *R commands.* No R is used any more (Scanpy + LIANA in Python). Code snippets are in the Supplement and
   the repository.

## Reviewer 3
- The repository is complete: README, installation, quick start, tests, numbered reproduction scripts,
  configs and a user guide ([[GitHub URL + Zenodo DOI]]).
- The manuscript was edited by [[a native speaker / professional service]].

## Reviewer 4
- CC-Tempo is now a pip-installable package with a command-line interface, a Python API and a web
  application ([[Hugging Face Space URL]]). Users choose a trained model and starting cells, then knock
  out ligand families, add cytokines or set gene levels, and obtain predicted fate distributions. A user
  guide is provided (Supplementary Note [[x]]; docs/USER_GUIDE.md).
- Researchers can use it to (i) rank signalling channels for a fate of interest, (ii) design media
  (cytokine dose and timing) for directed differentiation, and (iii) generate testable hypotheses
  (e.g. which lineage's ligands support a given progenitor fate).
