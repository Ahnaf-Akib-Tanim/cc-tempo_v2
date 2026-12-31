"""Proliferation weights (birth - death), following PRESCIENT with a corrected smoothing step.

Reviewer 2 asked (Q4) why the mean of z-scores is used and (Q5) whether Eq. 11 is right.
* Score: s_i = mean_g z_ig over genes g of a set (cell cycle / apoptosis). Averaging z-scores
  gives every gene equal weight regardless of its expression level (otherwise a few highly
  expressed genes dominate) -- the same idea as Seurat AddModuleScore / scanpy score_genes. We
  also provide 'scanpy' scoring (control-gene corrected, `control_corrected_score`) for a
  robustness check; `scripts/15_growth_control.py` compares the two.
* Smoothing (Eq. 11, corrected): personalised graph diffusion on a kNN graph
      s^(k+1) = (1 - a) s^(0) + a A s^(k),   A = row-normalised kNN adjacency, 0 < a < 1,
  which converges to s* = (1 - a)(I - aA)^(-1) s^(0) (spectral radius of aA < 1).
* Rates: logistic maps of the smoothed scores, b(s) = b_min + (b_max - b_min) / (1 + exp(-4 (s - c) / w)).
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def zscore_score(X, gene_idx):
    """Mean z-score over genes; X is (cells, genes) log-expression (dense)."""
    sub = np.asarray(X[:, gene_idx], dtype=np.float64)
    mu, sd = sub.mean(0), sub.std(0)
    sd[sd == 0] = 1.0
    return ((sub - mu) / sd).mean(1)


def control_corrected_score(X, gene_idx, n_bins=25, ctrl_size=50, seed=0):
    """Scanpy/Seurat `score_genes`: mean target expression minus mean of expression-matched controls.

    Genes are binned by mean expression across cells; for every gene in the set, `ctrl_size` control
    genes are drawn from its own bin, so the score is corrected for the expression level of the set
    rather than only centred gene by gene. This is the robustness check Reviewer 2 asked for in Q4:
    it answers the worry that averaging z-scores could be driven by how highly expressed the
    cell-cycle genes happen to be.
    """
    # Never densify the whole matrix: the Weinreb log matrix is 130,887 x 25,289, which is 13 GB
    # dense in float32 and 26 GB in float64, and casting it was enough to get the Kaggle worker
    # OOM-killed. Gene means come straight from the sparse matrix and only the target and control
    # columns are ever materialised.
    means = np.asarray(X.mean(0)).ravel()
    order = np.argsort(means, kind="stable")
    # Rank-based bins, as scanpy does, so each bin holds a comparable number of genes.
    ranks = np.empty(len(means), dtype=np.int64)
    ranks[order] = np.arange(len(means))
    bins = np.minimum((ranks * n_bins) // max(len(means), 1), n_bins - 1)

    rng = np.random.default_rng(seed)
    gene_idx = list(gene_idx)
    target = set(gene_idx)
    control = set()
    for g in gene_idx:
        pool = np.where(bins == bins[g])[0]
        pool = pool[~np.isin(pool, list(target))]
        if len(pool) == 0:
            continue
        take = rng.choice(pool, min(ctrl_size, len(pool)), replace=False)
        control.update(int(c) for c in take)
    def col_mean(cols):
        sub = X[:, cols]
        sub = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
        return sub.astype(np.float64, copy=False).mean(1)

    if not control:                      # degenerate: every gene of the bin is in the set
        return col_mean(gene_idx)
    return col_mean(gene_idx) - col_mean(sorted(control))


def knn_smooth(score, emb, k=15, a=0.5, n_iter=20):
    nn = NearestNeighbors(n_neighbors=k).fit(emb)
    _, ind = nn.kneighbors(emb)
    s0 = np.asarray(score, float)
    s = s0.copy()
    for _ in range(n_iter):
        s = (1 - a) * s0 + a * s[ind].mean(1)
    return s


def logistic_rate(s, r_min, r_max, center, width):
    return r_min + (r_max - r_min) / (1.0 + np.exp(-4.0 * (s - center) / width))


def growth_rates(X, genes, emb, birth_genes, death_genes, k=15, a=0.5, n_iter=20,
                 birth=(0.3, 1.7, 0.25, 0.5), death=(0.3, 1.7, 0.1, 0.2), scoring="zscore",
                 X_all=None, genes_all=None, seed=0):
    """Return dict(birth, death, growth, birth_score, death_score). Defaults follow PRESCIENT.

    `scoring` is "zscore" (the default, used for every published result) or "scanpy"
    (control-gene corrected), which additionally needs `X_all`/`genes_all`, the full
    log-normalised matrix the control genes are drawn from. `scripts/15_growth_control.py`
    compares the two.
    """
    pos = {g: i for i, g in enumerate(genes)}
    bi = [pos[g] for g in birth_genes if g in pos]
    di = [pos[g] for g in death_genes if g in pos]
    if len(bi) < 5 or len(di) < 5:
        raise ValueError(f"too few cell-cycle ({len(bi)}) / apoptosis ({len(di)}) genes in dataset")

    if scoring == "zscore":
        raw_b, raw_d = zscore_score(X, bi), zscore_score(X, di)
    elif scoring == "scanpy":
        # Control genes must come from the whole transcriptome. Callers usually pass only the
        # cell-cycle and apoptosis columns as X, which would leave no pool to draw controls from
        # and silently reduce the score to a plain mean, so require the full matrix explicitly.
        if X_all is None or genes_all is None:
            raise ValueError("scoring='scanpy' needs X_all and genes_all: the control genes are drawn "
                             "from the whole transcriptome, not from the cell-cycle/apoptosis set")
        pos_all = {g: i for i, g in enumerate(genes_all)}
        bi_all = [pos_all[g] for g in birth_genes if g in pos_all]
        di_all = [pos_all[g] for g in death_genes if g in pos_all]
        raw_b = control_corrected_score(X_all, bi_all, seed=seed)
        raw_d = control_corrected_score(X_all, di_all, seed=seed)
    else:
        raise ValueError(f"unknown scoring {scoring!r}; use 'zscore' or 'scanpy'")

    sb = knn_smooth(raw_b, emb, k, a, n_iter)
    sd = knn_smooth(raw_d, emb, k, a, n_iter)
    b = logistic_rate(sb, birth[0], birth[1], birth[2], birth[3])
    d = logistic_rate(sd, death[0], death[1], death[2], death[3])
    return {"birth": b, "death": d, "growth": b - d, "birth_score": sb, "death_score": sd,
            "n_birth_genes": len(bi), "n_death_genes": len(di), "scoring": scoring}
