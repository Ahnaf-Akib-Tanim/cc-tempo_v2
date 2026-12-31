"""Reviewer 2 Q4: does a control-gene-corrected growth score change anything?

The published results score proliferation as the mean z-score over a cell-cycle or apoptosis gene
set. The reviewer asked whether that choice matters. The alternative is the Seurat/scanpy
construction, which subtracts the mean of expression-matched control genes instead of centring
each gene on its own mean. This script computes both on the same data and reports how far apart
they are, at three places where a difference could matter:

  1. the raw scores,
  2. the smoothed scores and the birth/death rates derived from them,
  3. the growth weight actually used by the loss, and the Sinkhorn weights per time point.

It writes work/<dataset>/results/growth_scoring_comparison.csv and prints a verdict. Retraining
is only warranted if the growth weights genuinely differ; the point of this script is to find out
before spending GPU time on it.

    python scripts/15_growth_control.py --config weinreb.yaml --root /kaggle/working
"""
import _common
import os

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from cctempo.data.genesets import APOPTOSIS, CELL_CYCLE
from cctempo.growth import control_corrected_score, knn_smooth, logistic_rate, zscore_score
from cctempo.runner import P
from cctempo.utils import load_config


def _dense(X):
    return np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)


def spearman(a, b):
    ra = pd.Series(a).rank().values
    rb = pd.Series(b).rank().values
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = _common.parser(__doc__, "weinreb.yaml")
    ap.add_argument("--n-bins", type=int, default=25)
    ap.add_argument("--ctrl-size", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=3,
                    help="control genes are sampled, so repeat to show the choice is stable")
    args = ap.parse_args()
    cfg = load_config(_common.cfg_path(args.config), args.set)
    pc = cfg["prepare"]
    work = P(cfg, "work", args.root)

    adata = ad.read_h5ad(P(cfg, "h5ad", args.root))
    tk = pc["time_key"] if pc["time_key"] != "auto" else adata.uns["cct_time_key"]
    print(f"[data] {adata.shape[0]} cells x {adata.shape[1]} genes")

    allg = list(adata.var_names)
    pos_all = {g: i for i, g in enumerate(allg)}
    bi_all = [pos_all[g] for g in CELL_CYCLE if g in pos_all]
    di_all = [pos_all[g] for g in APOPTOSIS if g in pos_all]
    print(f"[genes] {len(bi_all)} cell-cycle, {len(di_all)} apoptosis genes present")

    # The embedding the smoothing runs on must match build_data: PCA on the standardised model genes.
    from cctempo.ccc.liana_prior import v1_features  # noqa: F401  (import parity with 03)
    from cctempo.data.preprocess import select_genes
    genes = select_genes(adata, pc["n_hvg"], [])
    Xm = _dense(adata[:, genes].X).astype(np.float32)
    mu, sd = Xm.mean(0), Xm.std(0)
    sd[sd == 0] = 1.0
    Xs = np.clip((Xm - mu) / sd, -10.0, 10.0, out=Xm)   # reuse Xm's buffer
    del Xm
    rng = np.random.default_rng(0)
    fit = rng.choice(Xs.shape[0], min(60000, Xs.shape[0]), replace=False)
    Z = PCA(n_components=pc["n_pcs"], random_state=0).fit(Xs[fit]).transform(Xs).astype(np.float32)
    del Xs
    emb = Z[:, :min(30, pc["n_pcs"])]

    # Keep the full matrix sparse. Densifying it is 13 GB in float32 and got the Kaggle worker
    # OOM-killed (exit 137); only the ~160 cell-cycle and apoptosis columns are materialised.
    X_all = adata.X
    Xg_b, Xg_d = _dense(X_all[:, bi_all]), _dense(X_all[:, di_all])
    print(f"[memory] full matrix kept sparse; densified {Xg_b.shape[1] + Xg_d.shape[1]} columns")

    # Published scoring.
    z_b_raw, z_d_raw = zscore_score(Xg_b, range(len(bi_all))), zscore_score(Xg_d, range(len(di_all)))
    z_b, z_d = knn_smooth(z_b_raw, emb), knn_smooth(z_d_raw, emb)
    z_birth = logistic_rate(z_b, 0.3, 1.7, 0.25, 0.5)
    z_death = logistic_rate(z_d, 0.3, 1.7, 0.1, 0.2)
    z_growth = z_birth - z_death

    tcol = adata.obs[tk].astype(float).values
    times = sorted(set(tcol))
    rows = []
    for seed in range(args.seeds):
        c_b_raw = control_corrected_score(X_all, bi_all, args.n_bins, args.ctrl_size, seed)
        c_d_raw = control_corrected_score(X_all, di_all, args.n_bins, args.ctrl_size, seed)
        c_b, c_d = knn_smooth(c_b_raw, emb), knn_smooth(c_d_raw, emb)
        c_birth = logistic_rate(c_b, 0.3, 1.7, 0.25, 0.5)
        c_death = logistic_rate(c_d, 0.3, 1.7, 0.1, 0.2)
        c_growth = c_birth - c_death

        rec = {"seed": seed,
               "pearson_birth_raw": float(np.corrcoef(z_b_raw, c_b_raw)[0, 1]),
               "pearson_death_raw": float(np.corrcoef(z_d_raw, c_d_raw)[0, 1]),
               "pearson_birth_smoothed": float(np.corrcoef(z_b, c_b)[0, 1]),
               "pearson_death_smoothed": float(np.corrcoef(z_d, c_d)[0, 1]),
               "pearson_growth": float(np.corrcoef(z_growth, c_growth)[0, 1]),
               "spearman_growth": spearman(z_growth, c_growth),
               "growth_mean_zscore": float(z_growth.mean()),
               "growth_mean_scanpy": float(c_growth.mean()),
               "growth_mean_abs_diff": float(np.abs(z_growth - c_growth).mean()),
               "growth_max_abs_diff": float(np.abs(z_growth - c_growth).max())}
        # The loss uses exp(growth * dt) as a per-cell Sinkhorn weight: compare those directly.
        for t in times:
            m = tcol == t
            wz = np.exp(z_growth[m]); wc = np.exp(c_growth[m])
            wz, wc = wz / wz.sum(), wc / wc.sum()
            rec[f"sinkhorn_weight_L1_t{t:g}"] = float(np.abs(wz - wc).sum())
        rows.append(rec)
        print(f"[seed {seed}] growth r = {rec['pearson_growth']:.4f}, "
              f"mean |diff| = {rec['growth_mean_abs_diff']:.4f}")

    df = pd.DataFrame(rows)
    out = os.path.join(work, "results")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "growth_scoring_comparison.csv")
    df.to_csv(path, index=False)

    r = df["pearson_growth"].mean()
    wl1 = df[[c for c in df if c.startswith("sinkhorn_weight_L1")]].values.mean()
    print()
    print(f"[result] growth-rate Pearson r = {r:.4f} (mean over {args.seeds} control samples)")
    print(f"[result] Spearman r            = {df['spearman_growth'].mean():.4f}")
    print(f"[result] mean |growth diff|    = {df['growth_mean_abs_diff'].mean():.4f} "
          f"(growth spans {z_growth.min():.2f} to {z_growth.max():.2f})")
    print(f"[result] mean Sinkhorn weight L1 distance = {wl1:.4f}")
    print(f"[saved] {path}")
    print()
    # These thresholds are a judgement call, not a standard: r > 0.95 means the two scores rank and
    # scale cells almost identically, and L1 < 0.05 means under 2.5% of the Sinkhorn mass moves
    # between cells (L1 between two probability vectors runs from 0 to 2). They are stated here so a
    # reader can apply their own.
    print(f"[verdict] thresholds used: growth r > 0.95 (got {r:.4f}) and "
          f"Sinkhorn weight L1 < 0.05 (got {wl1:.4f}).")
    if r > 0.95 and wl1 < 0.05:
        print("[verdict] The two scorings agree closely on both. The published results do not depend "
              "on the choice, and retraining with the scanpy score is not warranted.")
    elif r > 0.95:
        print("[verdict] The scores agree in shape (r is high) but the Sinkhorn weights shift more "
              "than the threshold allows. Whether that matters depends on how sensitive the loss is "
              "to those weights; a single retrained seed would settle it more cheaply than a grid.")
    else:
        print("[verdict] The two scorings DIFFER materially. Retraining with scoring='scanpy' is "
              "needed before claiming the choice does not matter.")


if __name__ == "__main__":
    main()
