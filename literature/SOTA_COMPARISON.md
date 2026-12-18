# CC-Tempo v2 vs published state of the art (2026-12-18)

The published numbers come from the PDFs in `pdfs/`. Our numbers come from `TODO_PLAN.md` (Phases 3.2c, 3.4,
5.0b, 4.5). The raw Weinreb result CSVs are not in this folder, so re-check against `work/weinreb/results`
before anything goes into the paper.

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
| **Ours (v2), MC PCC, 5 seeds** | PRESCIENT (our re-run) | 0.472 ± 0.014 | |
| | WOT | 0.491 | |
| | **v2_meanfield** | **0.500 ± 0.004** | vs PRESCIENT +0.034 [0.018, 0.051], Holm p = 0.003 |
| | ctrl_shuffled / ctrl_random | 0.482 / 0.505 | vs shuffled: Holm p = 0.08; random equals or beats v2 |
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
| **Ours** | v2_meanfield / PRESCIENT | W2 (our space) | 11.0 / 9.3 (**v2 worse**) |
| | v2_meanfield / PRESCIENT | KL bits | 16.8 / 7.1 (**v2 worse**) |

**How to read it.** The metrics differ (W1 vs W2) and so does the embedding, so the numbers cannot be
compared directly. Even so, two points stand out:
- CytoBridge's own interaction gain is 0.3% (6.868 → 6.847), yet they call it evidence of "genuine
  interaction forces". It has no shuffled or random control. Our controls show that a gain this small
  does not identify communication. That is a fair and citable point in our favour.
- On interpolation, v2 is worse than PRESCIENT. To compare with CytoBridge we would need to compute W1
  on their 50-PC embedding (cheap to add to the evaluation; check whether their code is public).

## 3. Where we go beyond the SOTA (no published comparison exists)

- **Lineage-traced fate evaluation of an interaction model.** CytoBridge, scIMF and Meta FM report only
  distribution distances. None of them evaluates clonal fate bias.
- **Capacity-matched negative controls** (signal off, shuffled receptors, random genes). None of the
  interaction papers has them.
- **Perturbation data.** On cytokine media with clone-matched shifts, v2 improves Day-6 composition L1
  over PRESCIENT a lot (Epo 0.23 vs 1.48, M-CSF 0.06 vs 1.16). However, the shuffled and random controls
  match it, and held-out media fail for every model. Meta FM is built for that generalisation task, so
  it is the natural method to try there.

## 4. Where the SOTA is ahead

- Growth / unbalanced transport (CytoBridge, TIGON, DeepRUOT): we have none. PRESCIENT showed that growth
  is the biggest single factor for Weinreb fate PCC (0.196 → 0.347).
- Distribution fit at held-out time points: v2 is worse than PRESCIENT.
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
