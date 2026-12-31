# TODO plan: what to do, in what order

This is the working checklist for the CC-Tempo revision. Tick boxes as you go.
Training runs on **Kaggle** (GPU T4 ×2). Your laptop is only for reading results and writing.
After each Kaggle stage, download `cct_outputs.zip`, unzip it into this folder (it creates/updates
`work/…/results`), and send me the zip or tell me what ran. I will read the numbers and update the
paper text and the next steps.

Budget assumptions: about 20–25 training runs per week (Kaggle: 30 GPU-h/week, 12 h/session).
"Seeds" below replace the paper's 100 repeated trainings. With 3–5 seeds we use paired bootstrap
over the ~1,461 progenitors plus seed-level tests (see `cctempo/evaluate/stats.py`). That is
statistically sound and is what the reviewers asked for ("more evaluation indexes").

---

## Phase 0: setup (≈30 min, once)
- [x] 0.1 GitHub repo: https://github.com/Ahnaf-Akib-Tanim/cc-tempo_v2 (code pushed; `raw/` and `work/` stay local via `.gitignore`).
- [x] 0.2 Kaggle: verify your phone. New Notebook → Import `kaggle/cctempo_kaggle_runner.ipynb` →
      Accelerator **GPU T4 x2**, Internet **ON**. Read `kaggle/KAGGLE_GUIDE.md` once.
- [x] 0.3 How every Kaggle step works: set `STAGE` in cell 2 → **Save Version → Save & Run All (Commit)** →
      wait (browser can be closed) → download `cct_outputs.zip` from the version's Output → send it to me.
      For the next stage, **+ Add Input → Your Work → latest version of this notebook**, change `STAGE`, and run again.
- [x] 0.4 Locally: `pip install -e .[dev]` then `pytest -q tests`. **8 passed in 23 s** (verified
      2026-12-21 in a clean venv: Python 3.13.14, torch 2.16.0+cpu, scikit-learn 1.10.0, numpy 2.5.5).
      Confirmed the `[dev]` extra alone is enough: POT is not needed because `sinkhorn.py` falls back to
      a pure-torch implementation when geomloss is absent. Only warning is a sklearn FutureWarning that
      `LogisticRegression(C=...)` is deprecated in favour of `alpha=1/C` (removal in 1.14) — harmless
      now, but worth changing before it breaks.
- [x] 0.5 After you change code locally (or I do): `git add -A && git commit -m "..." && git push`.
      The notebook always pulls the latest code.

## Phase 1: data (STAGE `A`, Accelerator None; ≈1–1.5 h)
- [x] 1.1 STAGE `A`: download Weinreb, LIANA (7 methods), build `data.pt`. 1461 progenitors confirmed.
- [x] 1.2 LR selection reviewed: top-K raised from 64 to 128 (see PROJECT_STATUS.md).
- [x] 1.3 `STAGE = 'A+B+C'` done (128 pairs, data.pt rebuilt, synthetic benchmark, timing).

## Phase 2: synthetic ground truth: done once, re-run after the model fix
- [x] 2.1 First run (STAGE `B`). Communication-coupled model recovers the dose effect; autonomous models
      cannot; no false effect at β = 0. Two problems found and fixed in code: (a) exogenous doses did not
      train (gradient was cut), (b) decoy channels had large knockout effects (channels used as hidden
      state features) → signals are now centred on a reference field (docs/DERIVATIONS.md §1).
- [x] 2.2 Re-run STAGE `B` with the fixed model. **Done 2026-12-21 (`B0+B`, version 6), 3 seeds.**
      Results (`work/synthetic/results/`), all from the post-fix model:
      * *Dose response, beta = 1.5.* True fate fraction 0.455 / 0.127 / 0.032 across doses e0/e0.5/e1.
        v2_meanfield 0.433 / 0.056 / 0.027 (MAE 0.037); v2_mf_sparse MAE 0.035. PRESCIENT, ctrl_off and
        v2_local each predict ONE fixed value at every dose (spread 0.000, MAE 0.144 / 0.144 / 0.150).
        Four-fold error reduction, and the autonomous models fail structurally, not merely numerically.
      * *Null, beta = 0.* True fraction 0.506 at every dose; v2_meanfield 0.584 / 0.582 / 0.580
        (spread 0.004). True-channel knockout effect 0.009, the SMALLEST of six channels, rank 6 of 6 in
        6/6 runs. No false positive.
      * *True vs decoy, beta = 1.5.* True 0.835 vs decoy mean 0.301 = 2.8x separation, so the decoy
        problem of 2.1 is fixed. BUT mean rank of the true channel is 3.5 of 6: decoys frequently
        outrank it in a single run, and ctrl_shuffled shows the same separation (0.785 vs 0.309).
        So: detectable on average, NOT identifiable per run. Write it that way. This is the same
        conclusion as 3.4 and the Weinreb nogradR result, now confirmed where ground truth is known.
      Original note on why this was overlooked for so long, kept: it was
      overlooked for a long time: every synthetic number in `work/synthetic/results` still came from the
      pre-fix model of 2.1, i.e. from the very run that found the exogenous-dose and decoy-channel bugs,
      so Figure 2's ground-truth evidence rested on a model with known bugs in the mechanism it
      demonstrates. Stage B alone would not have fixed it: train_one skips a run whose run_summary.json
      exists, and the generator only writes data_beta*.pt when missing, so new stage B0 sets both aside
      first. Note the restore summary prints `work/synthetic: data.pt NO, finished runs 0` even when the
      folder is full, because that check looks for data.pt and runs/, not data_beta*.pt and runs_c_beta*/.

## Phase 3: Weinreb main experiments (the core of the paper)
- [x] 3.1 Timing (STAGE `C`): 50 epochs = 0.30 min (PRESCIENT), 0.47 min (v2). So runs use 2,500 epochs
      (as in v1): ~15–24 min training + ~10 min evaluation per run.
- [x] 3.2 `B+D+E` (no Weinreb runs: input not restored), then `A+D+E`: 15/20 tier-1 runs finished.
      All 5 v2_meanfield seeds diverged (centred signal scales down to 1e-3). Fixed: scale floor +
      bounded signal + skip of diverged steps (docs/DERIVATIONS.md §1). PRESCIENT 0.472, ctrl_off 0.469,
      v1 0.456, ctrl_shuffled 0.496 (old signal, now marked stale), v2_local 0.431, WOT 0.491 (MC PCC).
- [x] 3.2b `D+E` failed: `work/` was never restored from the attached input (in no version so far).
      Restore now searches every depth of /kaggle/input and lives in scripts/kaggle_run.py.
- [x] 3.2c `A+D+E` again: all 20 tier-1 runs finished (1 diverged step skipped). Monte-Carlo fate-bias PCC
      (mean ± sd over seeds): **v2_meanfield 0.500 ± 0.004** (5/5 seeds above every PRESCIENT seed), WOT 0.491,
      ctrl_shuffled 0.475 (2 seeds), PRESCIENT 0.472 ± 0.014, ctrl_off 0.469, v2_local 0.466, v1 0.456, OT-CFM 0.27.
      Paired bootstrap v2_meanfield − PRESCIENT: +0.034 [0.018, 0.051], Holm p = 0.003. KL bits at Day 4 are
      worse than PRESCIENT (5.6 vs 3.8); W2 and L1 composition are better.
- [x] 3.3 Decision point: v2_meanfield beats PRESCIENT, ctrl_off and v1 on Weinreb. The shuffled control
      has only 2 seeds, so 3 more are added to tier 2 and 07_evaluate now also tests against ctrl_shuffled.
- [x] 3.4 `W2+B` (restore from the attached version worked). Weinreb MC PCC: **ctrl_random 0.505 (2 seeds)**,
      v2_meanfield 0.500, v2 with CellPhoneDB/CellChat/NATMI pairs 0.486–0.489, ctrl_shuffled 0.482 (5 seeds),
      PRESCIENT 0.472. v2 − shuffled: +0.016 [0.005, 0.028], Holm p = 0.08. Held-out Day 4: v2 worse than
      PRESCIENT (KL 16.8 vs 7.1 bits, W2 11.0 vs 9.3).
      Synthetic (bounded signal): mean-field models recover the communication-driven fate (err 0.02–0.03 vs
      PRESCIENT 0.32) but so does ctrl_shuffled (0.05); without a dose, decoy knockouts (~1.0) dwarf the true
      channel (~0.1), also at β = 0; with a dose the true channel wins 3/3 (also for ctrl_shuffled, because the
      dose enters that channel by construction).
      **Reading:** population (mean-field) coupling improves fate prediction, but *which* LR channel carries it
      is not identifiable from unperturbed time courses: channel fields are collinear summaries of population
      composition. Channel identity needs perturbations → the cytokine experiment (Phase 4) is the key evidence.
      To discuss with the co-authors before the rewrite.

## Phase 4: cytokine perturbation (Kaggle; strongest biological evidence)
- [x] 4.1 `10_cytokine_experiments.py --evidence` (already run locally: results in
      `work/cytokine/results/evidence_*.csv`, M-CSF vs G-CSF on the same 187 clones, p < 1e-4).
- [x] 4.2 Cocktail verified (Supp Methods 2.5, 8.1): IL-3, FLT3-L, IL-11, IL-5, TPO, SCF, IL-6, EPO; arms on day 2:
      cocktail / M-CSF / G-CSF / EPO (SCF arm only in GEO metadata, Day 4 only). Config fixed; IL-11 and IL-5
      channels added, so F1's LIANA/build steps must run again (STAGE `F1+F2`).
- [x] 4.3 **Next version: `STAGE = 'F1+G1'` (Accelerator None)**. STAGE `F1` (prepare → LIANA → build), then STAGE `F2` (tier1 5 runs → tier2 leave-one-medium-out
      6 runs → evaluate → dose-response).
- [x] 4.4 Expected: v2 predicts the held-out medium's composition shift (M-CSF → more monocytes,
      G-CSF → more neutrophils). PRESCIENT cannot, because it has no input for the medium.

## Phase 5: neural tube, the PNAS system (Kaggle)
- [x] 5.0 `F1+G1`: cytokine data built (65,075 cells; progenitors: cocktail 662, M-CSF 713, G-CSF 495,
      Epo 106, SCF 145; clone-matched evidence holds). Neural tube: obs has only timepoint/rep/sample (no
      cell types, no SAG-dose column); timepoints D3–D8 plus 05h–20h (= Day 3 + hours, replicate r4 only).
      The prepare step stopped after inspect (no prepare_summary.json; cause not logged). Fixed: hour
      parsing, layer handling, and the runner now saves its full console log into the zip.
      Added scripts/13_early_progenitors.py (stage `EP`): PCC on CD34+ early progenitors (Weinreb Fig 5c,d)
      and the held-out-clone upper bound (Supp Methods 13.5), from saved predictions.
      **Next version: `STAGE = 'G1+F1+EP+F2'`.**
- [x] 5.0b `F1+G1+F2` ran **without GPU** (CUDA False): F1 done (data.pt with IL-11/IL-5); G1 annotation OK
      (FP/p3/pMN/p2/neurons appear from Day 4; NMP at Day 3) but saving failed on the key 'p0/p1';
      F2 trained only prescient_s0/s1 and v2_meanfield_s0 to epoch 420, then the 12 h limit. Fixed: marker
      name, empty-condition KL (SCF arm has Day 4 only), GPU guard, pack after every stage. Neural tube now
      trains on whole days 4–8 (Day 3.2–3.8 = r4-only interpolation points).
      EP run locally on the downloaded data (results/early_progenitors_*.csv): held-out-clone ceiling
      0.556 (all) / 0.478 (most immature half); v2_meanfield 0.500 / 0.382, PRESCIENT 0.472 / 0.349,
      WOT 0.491 / 0.334, ctrl_random 0.505 / 0.393. v2 > PRESCIENT in the immature half (+0.039, Holm
      p = 0.004) and > ctrl_shuffled (+0.025, p = 0.012); = ctrl_random. Most immature quarter: n.s.
      **Next version: `STAGE = 'G1+F2+G2'` with GPU T4 x2.**
- [x] 5.0c `G1+F2+G2` (GPU): G1 done. F2 done, but restored the F1+G1 version, so cytokine data.pt was the
      OLD build (GM-CSF channel, no IL-11/IL-5). G2 failed: time_key 'timepoint' made 03 read '05h' (fixed:
      back to auto/cct_time). Cytokine results (results/cytokine_*): per-medium composition much better
      than PRESCIENT (Day-6 L1: Epo 0.17 vs 1.48, M-CSF 0.10 vs 1.16, G-CSF 0.32 vs 0.74, cocktail 0.26 vs 0.43);
      clone-matched shifts in the right direction for the large contrasts (G-CSF − M-CSF obs +0.19, pred
      +0.35…+0.70; M-CSF − cocktail obs −0.13, pred −0.01…−0.02) with per-cell r 0.1–0.3 (PRESCIENT ~0),
      but magnitudes too large and spurious shifts where none are observed (G-CSF/Epo vs cocktail);
      held-out medium FAILS (dose of an unseen cytokine is never trained, stays 1.0). The one shuffled run
      also fits composition → specificity not shown yet. Added ctrl_shuffled/ctrl_random ×3 to cytokine
      tier 1, scripts/14_cytokine_shifts.py; F1 now sets earlier cytokine runs aside.
      **Next version: `STAGE = 'G2+F1+F2'` (attach THIS version).**
- [x] 4.5 `G1+F1+F2` (GPU, corrected cocktail incl. IL-11/IL-5; 18 runs). Day-6 composition L1 (mean over
      seeds): PRESCIENT Epo 1.48 / G-CSF 0.73 / M-CSF 1.16 / cocktail 0.44; v2 0.23 / 0.22 / 0.06 / 0.33;
      ctrl_shuffled 0.13 / 0.13 / 0.09 / 0.14; ctrl_random 0.12 / 0.10 / 0.15 / 0.21. Clone-matched shifts
      (14_cytokine_shifts): G-CSF→M-CSF obs −0.19, pred v2 −0.51 / shuffled −0.71 / random −0.66, per-cell r
      0.09 / 0.10 / 0.13; Epo→M-CSF obs −0.18, pred −0.38 / −0.33 / −0.34, r 0.26 / 0.35 / 0.34. Held-out
      medium fails for every model. Within-medium progenitor PCC: PRESCIENT best in Epo/SCF/M-CSF.
      **Conclusion: the media effects are learned from knowing the medium; real LR pairs add nothing
      over shuffled or random genes. LR specificity is not supported on any dataset.**
      Neural-tube tier 1 now includes ctrl_shuffled/ctrl_random. **Next version: `STAGE = 'G2'`.**
- [x] 5.2b `G2+WD` (GPU, 2 h, from Ahnaf's cc-tempo-f1 version; first run from Jonayed's Kaggle account).
      Neural tube trained (10 runs: v2 3, PRESCIENT 3, ctrl_shuffled 2, ctrl_random 2, 1500 epochs).
      **Composition L1 (mean over seeds), Day 5 / 6 / 7 / 8:** v2 0.24/0.24/0.29/0.29, ctrl_shuffled
      0.21/0.26/0.31/0.31, ctrl_random 0.32/0.24/0.31/0.31, PRESCIENT 0.56/0.36/0.27/0.32. W1 on the 30 PCs,
      same days: v2 9.43/10.57/10.30/10.43, shuffled 9.18/10.00/10.14/10.46, random 9.55/10.27/10.10/10.86,
      PRESCIENT 11.25/11.47/10.47/11.38. **Reading: coupling beats PRESCIENT clearly at Days 5-6, but the
      gene controls match v2 everywhere -> LR specificity is not supported on the neural tube either, the
      same result as Weinreb (3.4) and cytokine (4.5).** KL at Day 8 = 6.9 bits (Day 4 9.0), far from the
      PNAS 0.3 bits, but on 30 PCs rather than their gene panel.
      **`endo_hh_ko.csv` was NOT written:** the only Shh pair in LIANA's top-48 is the *forced exogenous*
      SAG channel (Shh->Smo), so there was no endogenous Hedgehog channel to knock out, and TODO 5.3's
      first question is still open. Fixed: `prepare.force_endogenous_pairs` (new option in select_pairs)
      now forces `Shh>Ptch1_Smo` in as an endogenous HH channel. **Next version: `STAGE = 'G2'` again**
      (it rebuilds data.pt and retrains; the old runs are left in place, so delete work/neural_tube/runs
      run `STAGE = 'G0+G2'`: the new stage G0 sets the old runs aside, as F1 does for cytokine).
      WD done: W1 (CytoBridge metric) now in every Weinreb run's metrics. Weinreb Day-4 W1 (mean over
      seeds): ctrl_shuffled 6.98, ctrl_random 7.01, v2_meanfield 7.05, ctrl_off 7.23, PRESCIENT 7.26,
      v1 7.27, v2_local 7.95; held-out-Day-4 runs: PRESCIENT 8.50 vs v2 10.24 (v2 interpolates worse).
- [x] 5.2c `G0+G2` (GPU, 1 h 15 m, version 2). The `force_endogenous_pairs` fix worked: the log now
      prints `endogenous Hedgehog pairs: ['Shh->Ptch1_Smo', 'Shh->Ptch1']` and all three TODO-5.3 files
      were written. data.pt was rebuilt, so the absolute numbers below replace 5.2b's, which came from
      the pre-fix prior.
      **W1 on the 30 PCs (mean over seeds), Days 3.21/3.42/3.62/3.83/4/5/6/7/8:**
      v2 12.81/12.40/11.29/10.94/8.06/9.13/10.09/10.00/10.23;
      ctrl_shuffled 12.63/12.44/11.42/11.23/8.57/10.13/10.89/10.94/10.89;
      ctrl_random 13.36/12.57/11.31/11.06/8.40/9.74/10.07/10.27/10.77;
      PRESCIENT 14.10/13.19/12.25/12.23/9.67/11.22/11.20/10.58/11.85.
      **v2 now has the lowest W1 at 7 of 9 days** (shuffled wins Day 3.21 by 0.18, random wins Day 6 by
      0.03) and beats PRESCIENT at every day, by 1.1-2.1. This is a stronger coupling result than 5.2b's,
      but the gene controls still sit within ~0.3-1.0 of v2, so **LR specificity remains unsupported**;
      what the rebuilt prior changed is the size of the *coupling* gain, not the control gap.
      Composition L1, same days: v2 0.62/1.24/1.38/1.17/0.83/0.26/0.29/0.28/0.26, shuffled
      0.54/1.09/1.32/1.15/0.71/0.27/0.36/0.29/0.26, PRESCIENT 0.67/1.23/1.45/1.34/0.81/0.60/0.34/0.28/0.36.
      L1 stays mixed: v2 best at Days 5 and 7, shuffled at the early days. KL falls 23.5 bits (Day 3.21)
      -> 6.1 bits (Day 8).
      **5.3 answers:**
      - `endo_hh_ko.csv`: **no.** Zeroing the endogenous Shh channel barely moves the trajectory - the
        largest change at any day is Day 8 FP 0.434 -> 0.390 and Neuron 0.312 -> 0.345, and the sign is
        not even consistent (Day 7 FP *rises*, 0.572 -> 0.590). The late p3->FP drift is therefore an
        artefact of the drift field itself, not of population Hedgehog signalling. Worth stating in the
        paper as a negative result: the model reproduces FP specification without using the LR channel
        that biology says drives it.
      - `landscape_by_day.csv`: **only weakly.** FP-majority basin mass goes
        0.46/0.43/0.38/0.39/0.51/0.51/0.57/0.41/0.49/0.42 across frozen days - it rises to a Day-5 peak
        then falls back, so there is no monotonic deepening to report. The clean signal is instead that
        the progenitor basins (p2, p3, pMN, p0_p1) empty out after Day 4 while Neuron mass grows
        0.20 -> 0.36.
      - `kl_bits.csv`: 23.5 -> 6.1 bits over the time course (see above), against the PNAS paper's 0.3
        bits, but on 30 PCs rather than their gene panel, so not directly comparable.
- [x] 5.1 STAGE `G1` first, then send me `work/neural_tube/inspect.txt`. I need to confirm the time and
      cell-type columns (or the marker annotation) before training.
- [x] 5.2 STAGE `G2`: LIANA → build → tier1 (5 runs) → evaluate → `--analyze`.
- [x] 5.3 Key outputs (answered in 5.2c):
      - `endo_hh_ko.csv`: does knocking out endogenous Shh signalling remove the late p3→FP drift?
      - `landscape_by_day.csv`: does the FP basin deepen over time?
      - `kl_bits.csv`: fit quality in bits, comparable in spirit to the PNAS paper's 0.3 bits.

- [x] 5.4 STAGE `WD` (GPU, attach the version that holds the Weinreb runs; ~3–5 min per run): adds **W1**
      (Euclidean-cost OT on the 50 PCs, the CytoBridge NeurIPS 2025 metric) to every Weinreb run's
      `metrics_best.json` without redoing fate evaluation, then re-runs the WOT/OT-CFM baselines. Look at
      `w1_t4.0` in `results/summary.csv` for the held-out-Day-4 runs. CytoBridge reports 6.847 (DeepRUOT
      6.868, TIGON 8.40) on its own 50-PC embedding, so compare the *ranking* and the ratio to PRESCIENT,
      not the raw value (see literature/SOTA_COMPARISON.md). Can run together with G2: `STAGE = 'G2+WD'`.

## Phase 6: robustness + extras (tier 2/3, as budget allows)
- [x] 6.1 STAGE `W2`, Weinreb tier2 (GPU, version 3, 5 min: every tier-2 run already existed from the
      earlier Kaggle work, so the grid only re-evaluated). CCC-method robustness is **confirmed and the
      priors really do differ** - `lr_<method>.json` is swapped in at load time by `load_dataset`, and the
      per-method 128-pair sets share only ~51% of their pairs with `rank_aggregate` (cellchat 64/128,
      cellphonedb 66, natmi 65, connectome 65, singlecellsignalr 65, geometric_mean 65).
      **Fate-bias PCC (mean +- sd over seeds):** ctrl_random 0.5045+-0.0061 (2), v2_meanfield
      (rank_aggregate) 0.5004+-0.0042 (5), v2_meanfield_natmi 0.4887+-0.0067 (2), _cellphonedb
      0.4884+-0.0116 (2), _cellchat 0.4859+-0.0033 (2), ctrl_shuffled 0.4820+-0.0128 (5),
      v2_meanfield_hold4 0.4775+-0.0164 (2), prescient 0.4716+-0.0137 (5), ctrl_off 0.4685+-0.0155 (3),
      v2_local 0.4656+-0.0443 (2), v1 0.4558+-0.0144 (3).
      **Reading: swapping the CCC method moves the score by at most 0.015, well inside the controls'
      spread, and `ctrl_random` scores highest of all.** So the result is robust to how the LR prior is
      inferred - which also means it is robust in the unhelpful direction: no inference method beats
      random genes. Only v2_meanfield vs prescient survives as a paired difference (Cliff's delta 1.0,
      Mann-Whitney p 0.004) and even that does not survive Holm correction (p 0.218).
      Still open from this tier: the held-out Day-4 interpolation story (v2_meanfield_hold4 0.4775 vs
      prescient_hold4 0.4665) is weak on fate PCC, and 5.2b already showed v2 interpolates *worse* than
      PRESCIENT on W1 (10.24 vs 8.50). Worth one paragraph in the paper as a stated limitation.
- [x] 6.1b STAGE `W3`, Weinreb tier3 (GPU, version 4, 46 min, 12 new runs, no failures; 47 runs total).
      Added v2_meanfield and prescient seeds 5-9 (both now n=10) and the `v2_mf_nogradR` ablation.
      **Doubling the seeds fixed the power problem: v2_meanfield 0.5007+-0.0031 vs prescient
      0.4746+-0.0150, Cliff's delta 1.00, Mann-Whitney p 1e-4, and p_holm 0.0055 - it now survives
      multiple-comparison correction.** This is the headline paired number for the paper; at n=5 it was
      p_holm 0.218. Nothing else changed sign: vs ctrl_shuffled p_holm 0.92, and ctrl_random
      (0.5045) still edges v2 out (delta -0.50), so coupling is now statistically defensible while LR
      specificity remains unsupported.
      **`v2_mf_nogradR` collapses to 0.3815+-0.0389** - far below every other model including v1
      (0.4558) and ctrl_off (0.4685), Cliff's delta -1.00 against all of them. Cutting the gradient path
      through the receptor term (signal as a landscape parameter only) does not merely remove the gain,
      it breaks fate prediction. **Stability check done - it is NOT a training artefact, and the result
      is stronger than it first looked.** Both nogradR runs train cleanly for all 50 epochs and reach the
      *best validation loss of any run checked*: val 35.68 (s0) and 36.37 (s1) against v2_meanfield_s5
      36.47, s6 36.89 and prescient_s5 37.28. `gate_mean` is also effectively identical (0.848/0.867 vs
      0.841/0.843), so the signal is being used just as much - only the path by which it enters the drift
      differs. **So this is a clean dissociation: removing the receptor-gradient path fits the observed
      distributions slightly better while destroying clonal fate prediction (PCC 0.50 -> 0.38).** The
      gradient path is not what makes the model fit the data; it is what makes the learned field predict
      fate. This is the one place in the whole study where the LR *mechanism* (not the prior's gene
      identity) demonstrably earns its place, and it is worth a figure. Note it cuts against reading the
      distribution metrics as the primary endpoint - cf. 5.2c, where v2 won on W1, and 3.4/4.5/6.1, where
      the gene controls match v2 on fate PCC.
- [x] 6.2 Official PRESCIENT package run. **Done 2027-01-01** (Kaggle stage `PO`, 3 seeds, 2,500 epochs).
      **Feasible, verified 2027-01-01.** The torch 1.4.0 pin is from the old 0.0.x releases; prescient
      0.1.0 wants torch>=1.5 and runs on torch 2.16. pykeops is not needed (geomloss falls back to its
      tensorized backend). Driver: `scripts/16_prescient_official.py`, Kaggle stage **`PO`** (GPU).
      Fixed three crashes on the way: `export_prescient` wrote real times where PRESCIENT needs integer
      time indices; its `load_data` uses `torch.load` without `weights_only=False`, which torch >= 2.6
      refuses, so the driver supplies its own `init_task` and leaves their training loop alone; and the
      adapter's `step` did not re-enable grad, so PRESCIENT's autograd-based drift died inside
      `mc_fate_counts`, which is `@torch.no_grad`.
      **Result: PCC 0.375 +/- 0.014, AUROC 0.731 +/- 0.021** against our re-implementation's 0.475 /
      0.802 on identical data and evaluation. This revised the paper's own explanation of why our
      absolute scores exceed the published ones: the easier benchmark accounts for only 0.028 of the
      gap (published 0.347 -> official package 0.375), and the remaining 0.100 is our re-implementation
      being a stronger model than the original. The autonomous baseline is now called PRESCIENT-*style*,
      the official package is reported alongside it, and the AUROC-ceiling argument was dropped because
      the official package on our benchmark (0.731) stays below Yeo et al.'s 0.771.
- [ ] 6.3 Reviewer 2 Q4: control-gene-corrected growth score. `cctempo/growth.py` promised a 'scanpy'
      scoring in its docstring but never implemented one; now implemented as `control_corrected_score`,
      with `growth_rates(scoring="scanpy")` requiring `X_all`/`genes_all` because the control genes must
      come from the whole transcriptome. Comparison script: `scripts/15_growth_control.py`, wired as
      Kaggle stage **`GC`** (CPU, 5-10 min, needs the stage-A h5ad attached). Retraining only follows if
      the growth weights actually differ.
- [x] 6.3 Optional: more seeds for the two headline models (tier3).

## Phase 7: tool + paper (laptop)
- [ ] 7.1 Web tool: create a Hugging Face Space (Gradio, CPU). Upload `app/`, `cctempo/`, `configs/`,
      `app/requirements.txt`, one trained run folder plus its `data.pt` and classifier. Steps are in
      docs/USER_GUIDE.md and docs/RELEASE_CHECKLIST.md §4. **Blocked, checked 2026-12-21:** `data.pt`
      does not exist on this machine — it is built by stage A on Kaggle and was never fetched back, and
      `cctempo/api.py` cannot start the app without it. Size is not the issue (a run folder is 524 KB,
      all of `work/weinreb/runs/` is 20 MB). Fetch `data.pt` from the Kaggle output or re-run the prep
      stage locally, then start the app locally before touching Hugging Face.
- [x] 7.2 `python scripts/12_make_report.py --root .` → `results/RESULTS_REPORT.md` (all tables).
- [x] 7.2c Audited every headline number in `paper/manuscript_v2.md` against the result CSVs and turned
      the audit into `scripts/14_check_manuscript_numbers.py` (**84/84 pass**, exit 0). One real error
      found and fixed: the baselines were reported as 4, 4 and 3 seeds, but WOT and OT-CFM each have a
      fourth row whose condition is `interp_t4.0` and which carries no fate metrics, so all three have
      three usable seeds. Everything else matched, including the cytokine calibration figures. Note that
      the manuscript's synthetic "MAE" is the `fate_mean_err` column (mean per-progenitor error), not
      |mean_pred − mean_true|; the two differ for the coupled models and the script checks the former.
- [x] 7.2b Figures: `python scripts/13_make_figures.py` -> `paper/figures/` (PNG 300 dpi + vector PDF),
      captions drafted in `paper/figures/CAPTIONS.md`. Built fig2 (ligands redirect fate), fig3 (synthetic
      ground truth), fig4 (capacity controls), fig5 (endpoint conflict), fig6 (neural tube). Every panel
      is drawn from a CSV under `work/*/results/`, so a re-run regenerates them. Fig. 1 (concept) and the
      model schematic are also done: both are drawn with matplotlib by the same script, so the whole figure
      set rebuilds from one command. Fig. 1's percentages come from the measured results, not from
      illustration.
- [ ] 7.3 Rewrite the manuscript. **Draft written 2026-12-21: `paper/manuscript_v2.md`** (~4,600 words,
      Methods in Methods, derivations from docs/DERIVATIONS.md, all numbers verified by
      `scripts/14_check_manuscript_numbers.py`). Note it does *not* follow
      `paper/revised_manuscript_outline.md`, which predates the reframe and promises claims the controls
      do not support; treat that outline as superseded. Two things block finalising: the co-authors must
      choose Option A (the draft's framing, flagged in its header) or Option B, and the draft needs their
      review — in particular the correction that CC-Tempo v1 scores below the baseline it was published
      as beating.
- [x] 7.4 Fill the numbers into `paper/response_to_reviewers_draft.md`. Done 2026-12-21. The five
      remaining `[[...]]` all need something external: a GitHub/Zenodo URL, a Hugging Face URL, a booked
      proofread, a supplementary note number, and one control-gene-corrected growth score not yet run.
- [ ] 7.5 Language editing (Reviewer 3): get a native-English proofread or use a professional service before submission.
- [ ] 7.6 Make a GitHub release + Zenodo DOI and cite it in Code Availability.

## What to send me after each phase
The `cct_outputs.zip` (or just `work/*/results/` and any `*.log` with errors). Tell me which cells ran
and whether anything failed. I will update PROJECT_STATUS.md, the tables and the paper text.
