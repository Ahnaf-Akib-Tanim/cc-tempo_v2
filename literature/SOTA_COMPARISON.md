# CC-Tempo v2 vs published state of the art (updated 2026-12-20)

The published numbers come from the PDFs in `pdfs/`. Our numbers come from `TODO_PLAN.md` (Phases 3.2c, 3.4,
5.0b, 4.5, 6.1, 6.1b) and, since 2026-12-20, directly from `work/weinreb/results/runs_long.csv` with W1
computed for all 47 runs. Weinreb fate PCC now has 10 seeds for the two headline models, not 5.

## 1. Weinreb in vitro: neutrophil/monocyte fate bias of Day-2 progenitors (Pearson r)

| Source | Method | r | Notes |
|---|---|---|---|
| Weinreb 2020, Supp Fig 7b | WOT / PBA / FateID | 0.68 / 0.71 / 0.78 | **Not comparable:** all Day-2 cells in the Neu/Mono region (96k cells), parameters tuned on the test labels |
| PRESCIENT 2021, Fig 2f | WOT (empirical growth) | 0.150 | PRESCIENT protocol |
| PRESCIENT 2021 | FateID | 0.225 | |
| PRESCIENT 2021 | PRESCIENT, no growth | 0.196 ± 0.020 | 5 seeds |
| PRESCIENT 2021 | PRESCIENT, empirical growth | 0.347 ± 0.029 | lineage-traced cells only |
| PRESCIENT 2021 | PRESCIENT, expression-derived growth | 0.399 ± 0.025 | |
| PRESCIENT 2021 | PRESCIENT, all cells (test not in train) | 0.407 ± 0.019 | |
| PRESCIENT 2021 | held-out-clone upper bound | 0.487 | |
| CC-Tempo v1 (original paper) | v1 vs PRESCIENT | 0.52 vs 0.50 | 100 trainings. The audit shows the gain is not caused by communication. |
| **Ours (v2), MC PCC, 10 seeds** | PRESCIENT (our re-run) | 0.4746 ± 0.0150 | 10 seeds |
| | WOT | 0.491 | |
| | **v2_meanfield** | **0.5007 ± 0.0031** | 10 seeds; vs PRESCIENT delta 1.00, **Holm p = 0.0055** |
| | ctrl_shuffled / ctrl_random | 0.4820 / 0.5045 | vs shuffled Holm p = 0.92; **random still beats v2** |
| | v2_mf_nogradR (no receptor gradient) | 0.3815 ± 0.0389 | collapses below every model |
| | CellPhoneDB / CellChat / NATMI priors | 0.4884 / 0.4859 / 0.4887 | ~51% pair overlap with rank_aggregate |
| | held-out-clone ceiling | 0.556 | most immature half: 0.478 |
| Ours, most immature half (EP) | v2 / PRESCIENT / WOT / random | 0.382 / 0.349 / 0.334 / 0.393 | v2 > PRESCIENT +0.039, p = 0.004 |

**How to read it.** Our setup is easier than PRESCIENT's published one: our PRESCIENT gets 0.472
against their 0.35–0.41, our ceiling is 0.556 against their 0.487, and our WOT gets 0.491 against their
0.150. So the absolute numbers cannot be put next to the published ones. Only paired comparisons inside
our own pipeline are valid. Within the pipeline, v2 is about 90% of the ceiling (0.500/0.556); PRESCIENT
published about 84% (0.407/0.487). The paper must state the exact cell set, the classifier and the growth
handling, and explain why our WOT is so much stronger than PRESCIENT's WOT run (most likely growth rates
and epsilon). Reviewers will notice the gap.

## 2. Weinreb: held-out Day 4 (distribution matching)

| Source | Method | Metric | Value |
|---|---|---|---|
| CytoBridge (NeurIPS 2025), Table 7 | CytoBridge (mean-field interaction + growth) | W1, 50 PCs | **6.847 ± 0.003** |
| | DeepRUOT (same model, no interaction) | | 6.868 ± 0.003 |
| | TIGON / MIOFlow / SF2M / Meta FM | | 8.40 / 7.78 / 8.65 / 10.82 |
| **Ours, Day 4** | v2_mf_nogradR | W1, our PCs | **6.944** (best of ours) |
| | ctrl_shuffled / ctrl_random | | 6.983 / 7.005 |
| | v2_meanfield | | 7.033 |
| | ctrl_off / v1 / PRESCIENT | | 7.230 / 7.266 / 7.294 |
| **Ours, held-out Day 4** | PRESCIENT_hold4 / v2_hold4 | | 8.496 / 10.238 (**v2 worse**) |

**How to read it.** The metrics differ (W1 vs W2) and so does the embedding, so the numbers cannot be
compared directly. Even so, two points stand out:
- CytoBridge's own interaction gain is 0.3% (6.868 → 6.847), yet they call it evidence of "genuine
  interaction forces". It has no shuffled or random control. Our controls show that a gain this small
  does not identify communication. That is a fair and citable point in our favour.
- **The ratio comparison now favours us by an order of magnitude.** Raw W1 values are not comparable across
  embeddings, but the *gain over a non-coupled baseline in the same pipeline* is. Ours, at Day 4:
  v2 / PRESCIENT = 0.964, a 3.6% improvement. CytoBridge / DeepRUOT = 0.997, a 0.31% improvement. Our
  coupling gain is therefore about 12x theirs on the same dataset and the same family of metric.
- **But our own controls spend that advantage.** ctrl_shuffled gains 4.3% and ctrl_random 4.0% over
  PRESCIENT, both *more* than v2's 3.6%. So the gain is real and large, and it belongs to the mean-field
  architecture rather than to the LR prior's gene identity. CytoBridge cannot make either claim, because it
  ran no such control; the honest statement is that we measured what they asserted, and it came out
  bigger than theirs and not attributable to biology.
- On interpolation, v2 remains worse than PRESCIENT (10.238 vs 8.496 on held-out Day 4).

## 2b. Neural tube (no published model comparison exists on this dataset)

v2_meanfield has the lowest W1 at 7 of 9 timepoints and beats PRESCIENT at all 9 by 1.1-2.1. The gene
controls stay within 0.3-1.0. Maizels/Briscoe report no trajectory-model benchmark, so there is no external
number; the PNAS landscape paper's 0.3 bits is on a gene panel, not our 30 PCs, so our 6.1 bits at Day 8 is
not comparable to it.

## 2c. The endpoint conflict (new, and it affects how the paper is framed)

The two endpoints disagree about which model is best, on the same runs:

| Model | Fate PCC (higher better) | W1 Day 4 (lower better) |
|---|---|---|
| v2_meanfield | **0.5007** | 7.033 |
| ctrl_shuffled | 0.4820 | 6.983 |
| prescient | 0.4746 | 7.294 |
| v2_mf_nogradR | 0.3815 | **6.944** |

`v2_mf_nogradR` is the best distribution fit and the worst fate predictor, by a wide margin on both. Every
interaction paper cited here (CytoBridge, scIMF, DeepRUOT, Meta FM, TIGON) reports only the distribution
column. On that column alone, the ablation that destroys biological predictiveness would be declared the
winner. This is the strongest available argument that distribution distance is insufficient as a sole
endpoint for interaction models, and it is ours to make because we have the lineage-traced evaluation.

## 3. Where we go beyond the SOTA (no published comparison exists)

- **Lineage-traced fate evaluation of an interaction model.** CytoBridge, scIMF and Meta FM report only
  distribution distances. None of them evaluates clonal fate bias. Section 2c shows this is not a
  technicality: the two endpoints pick different winners.
- **A mechanism ablation.** Removing the receptor-gradient path (`v2_mf_nogradR`) separates "uses the
  population state" from "uses it through the LR mechanism". No interaction paper reports this.
- **CCC-method robustness.** Fate PCC moves at most 0.015 across CellPhoneDB, CellChat and NATMI priors
  that share only ~51% of their pairs. No interaction paper varies the inference method.
- **Capacity-matched negative controls** (signal off, shuffled receptors, random genes). None of the
  interaction papers has them.
- **Perturbation data.** On cytokine media with clone-matched shifts, v2 improves Day-6 composition L1
  over PRESCIENT a lot (Epo 0.23 vs 1.48, M-CSF 0.06 vs 1.16). However, the shuffled and random controls
  match it, and held-out media fail for every model. Meta FM is built for that generalisation task, so
  it is the natural method to try there.

## 4. Where the SOTA is ahead

- Growth / unbalanced transport (CytoBridge, TIGON, DeepRUOT): we have none. PRESCIENT showed that growth
  is the biggest single factor for Weinreb fate PCC (0.196 → 0.347).
- Distribution fit at held-out time points: v2 is worse than PRESCIENT (10.238 vs 8.496).
- Distribution fit at observed time points: v2 (7.033) does not beat our own gene controls (6.983, 7.005),
  so we cannot claim a best-in-class W1 even within our pipeline.
- Scale of benchmarks: CytoBridge and scIMF use 4–6 datasets with many baselines. We use 4 datasets with
  the PRESCIENT/WOT/OT-CFM baselines.

## 5. Suggested actions

1. **Done in code (2026-12-18):** W1 on 50 PCs (CytoBridge protocol) is now in `distribution_metrics`
   (`w1_t*` columns). Existing runs get it with Kaggle stage `WD`. Caveat: our 50 PCs come from z-scored,
   clipped 2,500 genes, while CytoBridge used its own preprocessing of 49,302 cells. The absolute W1 scale
   therefore differs. Compare rankings and ratios (v2/PRESCIENT, DeepRUOT/CytoBridge), not raw values. Then run CytoBridge once on Weinreb with our
   controls, if GPU time allows.
2. Write down the protocol differences from PRESCIENT 2021 (cell set, growth, classifier) and re-run WOT
   with their settings, or explain the 0.150 vs 0.491 gap.
3. Frame the contribution as **"population coupling helps fate prediction, and LR identity is not
   identifiable without perturbations"**. Our controls show this, and CytoBridge and scIMF do not test it.
