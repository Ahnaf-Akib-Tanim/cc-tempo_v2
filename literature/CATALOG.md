# Literature catalog

Papers related to CC-Tempo v2, collected 2026-12-18. PDFs are in [pdfs/](pdfs/), which is git-ignored
because the files are large and mostly under publisher copyright. Each entry says why the paper matters
for the revision. Section and item numbers refer to `TODO_PLAN.md` and `paper/revised_manuscript_outline.md`.

**Priority:** ★★★ = must cite / compare against; ★★ = cite in Introduction/Discussion; ★ = background.

---

## 1. Closest competitors: population dynamics with cell–cell interaction

These are the papers a reviewer will hold up against "mean-field landscape driven by LR signals".
None of them existed for v1. They must be cited, and at least the Discussion must say how CC-Tempo
differs from them.

| ★ | File | Paper | Link | Why it matters |
|---|---|---|---|---|
| ★★★ | `zhang2025_unbalanced_mean_field_sb.pdf` | Zhang, Wang, Sun, Li, Zhou. *Modeling Cell Dynamics and Interactions with Unbalanced Mean Field Schrödinger Bridge* (CytoBridge). NeurIPS 2025. | [arXiv:2505.11197](https://arxiv.org/abs/2505.11197) | Mean-field interacting SDE with growth, learned from snapshots. The interaction term is a learned kernel, with no LR prior. It is the closest method to v2_meanfield, so it is a natural extra baseline. |
| ★★★ | `jiang2025_scimf_interacting_mean_field.pdf` | Jiang, Zhang, Li, Wan. *Learning collective multi-cellular dynamics from temporal scRNA-seq via a transformer-enhanced Neural SDE* (scIMF). 2025. | [arXiv:2505.16492](https://arxiv.org/abs/2505.16492) | Interacting mean-field drift with attention and no predefined LR pairs. It supports our finding that population coupling helps while LR identity is not needed (Phase 3.4 / 4.5). |
| ★★★ | `atanackovic2024_meta_flow_matching.pdf` | Atanackovic, Zhang, Amos, Blanchette, Lee, Bengio, Tong, Neklyudov. *Meta Flow Matching: Integrating Vector Fields on the Wasserstein Manifold*. ICLR 2025. | [arXiv:2408.14608](https://arxiv.org/abs/2408.14608) | Conditions the flow on a population embedding (a GNN) to generalise to unseen populations or treatments. Relevant to the held-out-medium failure (Phase 4.5). |
| ★★ | `ruhrberg2026_cellbridge.pdf` | Ruhrberg Estévez, Huynh, Liu, … van der Schaar. *CellBRIDGE: Learning Cellular Trajectories via Interaction-Aware Alignment*. 2026. | [arXiv:2605.30635](https://arxiv.org/abs/2605.30635) | Puts directed LR interaction structure into the OT coupling between time points. A second LR-aware temporal model; check how they test LR specificity. |
| ★★ | `diisco2024_dynamic_interactions.pdf` | Park et al. *A Bayesian framework for inferring dynamic intercellular interactions from time-series single-cell data* (DIISCO). Genome Research 2024. | [doi:10.1101/gr.279126.124](https://doi.org/10.1101/gr.279126.124) | Time-resolved LR interactions with a Gaussian-process model. It infers interactions but does not predict fates. |

## 2. Temporal / trajectory baselines (methods in our benchmark)

| ★ | File | Paper | Link | Why it matters |
|---|---|---|---|---|
| ★★★ | `yeo2021_prescient.pdf` | Yeo, Saksena, Gifford. *Generative modeling of single-cell time series with PRESCIENT enables prediction of cell trajectories with interventions*. Nat Commun 2021. | [doi:10.1038/s41467-021-23518-w](https://doi.org/10.1038/s41467-021-23518-w) | The main baseline and the architecture v1 builds on. It defines the Weinreb fate-bias PCC protocol. |
| ★★★ | `hashimoto2016_population_diffusions_rnn.pdf` | Hashimoto, Gifford, Jaakkola. *Learning Population-Level Diffusions with Generative RNNs*. ICML 2016. | [PMLR v48](https://proceedings.mlr.press/v48/hashimoto16.html) | The potential-gradient SDE and Sinkhorn loss that PRESCIENT and CC-Tempo use. Cite it in Methods. |
| ★★★ | — (manual download, see below) | Schiebinger et al. *Optimal-transport analysis of single-cell gene expression identifies developmental trajectories in reprogramming* (Waddington-OT). Cell 2019. | [doi:10.1016/j.cell.2019.01.006](https://doi.org/10.1016/j.cell.2019.01.006) | The WOT baseline (MC PCC 0.491). |
| ★★★ | `tong2023_otcfm.pdf` | Tong et al. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport* (OT-CFM). TMLR 2024. | [arXiv:2302.00482](https://arxiv.org/abs/2302.00482) | The OT-CFM baseline (ODE and SDE). |
| ★★ | `tong2020_trajectorynet.pdf` | Tong, Huang, Wolf, van Dijk, Krishnaswamy. *TrajectoryNet*. ICML 2020. | [arXiv:2002.04461](https://arxiv.org/abs/2002.04461) | Dynamic-OT neural ODE. Background for the Introduction ("temporal models treat cells as autonomous"). |
| ★★ | `neklyudov2023_wasserstein_lagrangian_flows.pdf` | Neklyudov, Brekelmans, Tong, Atanackovic, Liu, Makhzani. *A Computational Framework for Solving Wasserstein Lagrangian Flows*. ICML 2024. | [arXiv:2310.10649](https://arxiv.org/abs/2310.10649) | Unifies OT, Schrödinger-bridge and unbalanced formulations. Gives the theory context for the mean-field term. |
| ★★ | `weiler2024_cellrank2.pdf` | Weiler, Lange, Klein, Pe'er, Theis. *CellRank 2: unified fate mapping in multiview single-cell data*. Nat Methods 2024. | [doi:10.1038/s41592-024-02303-9](https://doi.org/10.1038/s41592-024-02303-9) | Optional baseline (TODO 6.2 / reviewer list). Its real-time kernel uses WOT. |
| ★★ | `bunne2023_cellot.pdf` | Bunne et al. *Learning single-cell perturbation responses using neural optimal transport* (CellOT). Nat Methods 2023. | [doi:10.1038/s41592-023-01969-x](https://doi.org/10.1038/s41592-023-01969-x) | Perturbation-response baseline. Relevant to the cytokine experiment and to generalising to unseen media. |

## 3. Datasets

| ★ | File | Paper | Link | Why it matters |
|---|---|---|---|---|
| ★★★ | `weinreb2020_lineage_tracing.pdf` | Weinreb, Rodriguez-Fraticelli, Camargo, Klein. *Lineage tracing on transcriptional landscapes links state to fate during differentiation*. Science 2020 (bioRxiv preprint). | [doi:10.1126/science.aaw3381](https://doi.org/10.1126/science.aaw3381) | Hematopoiesis in vitro and the cytokine-perturbation datasets. Supplementary Methods 2.5 / 8.1 / 13.5 give the cocktail, the media arms and the held-out-clone ceiling. |
| ★★★ | `maizels2023_deep_dynamical_modelling.pdf` | Maizels, Snell, Briscoe. *Deep dynamical modelling of developmental trajectories with temporal transcriptomics* (bioRxiv 2023). Published as *Reconstructing developmental trajectories using latent dynamical systems and time-resolved transcriptomics*, Cell Systems 2024. | [doi:10.1101/2023.07.06.547989](https://doi.org/10.1101/2023.07.06.547989) | The neural-tube time course (sci-FATE2, ~45k cells) used in Phase 5. VelvetSDE is a possible baseline there. |

## 4. Landscapes and geometry of fate decisions (the PNAS line of work)

| ★ | File | Paper | Link | Why it matters |
|---|---|---|---|---|
| ★★★ | `cislo2025_waddington_landscape.pdf` | Cislo, Delás, Briscoe, Siggia. *Reconstructing Waddington's landscape from data*. **PNAS 122(49):e2521762122, 9 Dec 2025** (e-pub 3 Dec 2025). | [doi:10.1073/pnas.2521762122](https://doi.org/10.1073/pnas.2521762122) | Morse–Smale landscapes, a path-integral Fokker–Planck fit and morphogen-dependent landscapes for the neural tube. Our Phase 5 hypotheses (late p3→FP drift, deepening FP basin, KL bits) are framed against it. **Citation verified 2026-12-20 via PubMed (PMID 41337485, PMC12704731): the PNAS version does exist, so "Cislo et al., PNAS 2025" in the outline is correct and the bioRxiv preprint (10.1101/2025.08.11.669575) should not be cited instead.** |
| ★★ | `saez2022_geometrical_landscapes.pdf` | Sáez, Blassberg, Camacho-Aguilar, Siggia, Rand, Briscoe. *Statistically derived geometrical landscapes capture principles of decision-making dynamics during cell fate transitions*. Cell Systems 2022. | [doi:10.1016/j.cels.2021.08.013](https://doi.org/10.1016/j.cels.2021.08.013) | Signal-dependent landscapes fitted with approximate Bayesian computation; bifurcations against signal level. Precedent for our bifurcation diagrams against α. |
| ★ | `raju_siggia2023_geometrical_perspective.pdf` | Raju, Siggia. *A geometrical perspective on development*. 2023 review. | [arXiv:2305.03366](https://arxiv.org/abs/2305.03366) | Review for the Introduction (Waddington → Morse–Smale). |
| ★ | `zhang2025_dynamical_systems_scrnaseq_review.pdf` | Zhang, Sun, Peng, Li, Zhou. *Integrating Dynamical Systems Modeling with Spatiotemporal scRNA-seq Data Analysis*. Entropy 2025 (review). | [arXiv:2503.11347](https://arxiv.org/abs/2503.11347) | Recent review that covers landscapes, OT and interaction models. Useful for positioning the paper. |

## 5. Cell–cell communication inference (the LR prior)

| ★ | File | Paper | Link | Why it matters |
|---|---|---|---|---|
| ★★★ | `dimitrov2022_liana.pdf` | Dimitrov et al. *Comparison of methods and resources for cell-cell communication inference from single-cell RNA-Seq data* (LIANA). Nat Commun 2022. | [doi:10.1038/s41467-022-30755-0](https://doi.org/10.1038/s41467-022-30755-0) | The LR prior and the 7-method consensus. Supports the robustness analysis (Phase 3.4). |
| ★★★ | `dimitrov2024_liana_plus.pdf` | Dimitrov et al. *LIANA+: an all-in-one cell–cell communication framework*. Nat Cell Biol 2024 (bioRxiv preprint). | [doi:10.1101/2023.08.19.553863](https://doi.org/10.1101/2023.08.19.553863) | The Python implementation we use (liana-py). |
| ★★ | `jin2021_cellchat.pdf` | Jin et al. *Inference and analysis of cell-cell communication using CellChat*. Nat Commun 2021. | [doi:10.1038/s41467-021-21246-9](https://doi.org/10.1038/s41467-021-21246-9) | The v1 prior, replaced by LIANA (Reviewer 1c). Still one of the LIANA methods we compare. |

---

## Not downloaded: get these by hand

bioRxiv and Cell blocked automated downloads. Save each one in `pdfs/` under the file name given.

- `schiebinger2019_waddington_ot.pdf`: https://pmc.ncbi.nlm.nih.gov/articles/PMC6402800/ — use the "PDF" link
  on that page. It is **not** in the PMC open-access S3 buckets (tried `oa_comm`, `oa_noncomm` and the bare
  prefix: all 404), and Europe PMC returns 403, so it cannot be fetched by script. This is the only paper
  of the 21 still missing.

## Worth adding later (not yet searched or verified)

- TIGON (Sha et al., Nat Mach Intell 2024): growth plus dynamics from snapshots.
- CellPhoneDB v2/v5, NATMI, Connectome: the other LIANA methods named in Phase 6.1.
- scDiffEq, PI-SDE, and other neural-SDE fate models.

## What this literature means for the paper

1. Several groups (CytoBridge, scIMF, Meta Flow Matching) published mean-field / interacting-cell
   dynamics in 2024–25. "Cells are not autonomous" is therefore no longer new on its own. What CC-Tempo
   can still offer is the LR-structured, interpretable coupling together with lineage-traced and
   perturbation-based evaluation.
2. scIMF and CytoBridge learn interactions with no LR prior and still work. This matches our finding that
   shuffled and random gene controls perform as well as real LR pairs (Phases 3.4 and 4.5). The paper can
   present this honestly: "population coupling helps; LR channel identity is not identifiable from
   unperturbed time courses."
3. A reviewer may ask for CytoBridge or scIMF as baselines. Check whether their code is public and how much
   GPU time it needs before deciding.
