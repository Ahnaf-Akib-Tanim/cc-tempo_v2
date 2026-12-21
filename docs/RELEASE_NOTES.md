# CC-Tempo v2.0.0

A mean-field model of cellular dynamics in which each cell's potential landscape is tilted by
the ligand field produced by the whole population, rather than depending only on the cell's own
state. This release accompanies the revised manuscript.

## What is new since v1

**The model actually uses communication.** In v1 the potential was `U = net(x) + cc(y)`. Because
the two terms are additive, `∇ₓU` does not depend on the communication term at all, so
communication could not influence the dynamics. v2 conditions the landscape on the signal
(FiLM modulation plus a linear tilt), so the gradient does depend on it.

**The population enters the drift.** Signals are computed from the mean ligand level over the
current population, making the dynamics McKean–Vlasov: a cell's motion depends on the
distribution of all the others. Exogenous ligands enter through the same term, so the model can
be asked about culture conditions it was never trained on.

**Capacity-matched controls.** Four ablations share the architecture, capacity and training
schedule and differ only in what drives the signal: signal off, receptors shuffled, ligand genes
replaced by random genes, and the receptor-gradient path cut.

**A synthetic benchmark with known ground truth**, including a β = 0 null in which there is no
communication to find.

## Headline results

| | |
|---|---|
| Clonal fate prediction (Weinreb) | 0.501 ± 0.003 vs PRESCIENT 0.475 ± 0.015, 10 seeds each |
| ΔPCC, paired bootstrap | +0.031, 95% CI [0.015, 0.046], Holm p = 0.012 |
| Cytokine medium shifts | r = 0.78 (PRESCIENT r = 0.06) |
| Synthetic dose response | MAE 0.037 vs 0.144 for autonomous models |
| Neural tube | closest at 7 of 9 time points |

## What the controls show

The random-gene control reaches +0.029 [0.015, 0.044] — statistically indistinguishable from the
curated ligand–receptor prior. In the synthetic system the true channel outranks decoys 2.8-fold
on average but ranks only 3.5 of 6 per run. We therefore do **not** claim that the model
identifies which ligand–receptor channels drive differentiation; see the manuscript discussion.

## Fixes worth knowing about

- **Training stability.** Centred signals could be divided by a near-zero scale, so a small
  fluctuation became an enormous input and diverged; all five mean-field seeds failed. Fixed with
  a scale floor (0.25 × reference) and a soft bound at ±3.
- **Exogenous doses did not train** — the gradient path was cut, so dose parameters stayed frozen
  at their initial values.
- **Decoy channels had large knockout effects** because uncentred signals let a channel act as a
  disguised copy of the cell's own state. Signals are now centred on a reference field.
- **A restore bug was silently destroying results.** Runs restored earlier work from two sources
  and chose between them by file date, but those dates were meaningless for mounted inputs, so
  older copies overwrote newer ones. Now merged per file, newest wins. The repair run reported 708
  files kept that would previously have been lost.

## Reproducing

```bash
pip install -e .
python scripts/13_make_figures.py     # rebuilds every figure from work/*/results/
python scripts/12_make_report.py --root .
```

Stage-by-stage commands for the full set of runs are in `TODO_PLAN.md`. The complete set is
roughly 30 GPU-hours on 2× Tesla T4.

## Data

All datasets are previously published: Weinreb et al. (2020) at GEO GSE140802, and the sci-FATE2
neural tube data at GEO GSE236512. `raw/` and `work/` are not distributed.
