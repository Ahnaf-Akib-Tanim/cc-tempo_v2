"""TODO 6.2: run the *official* PRESCIENT package on our data and score it with our evaluator.

Our `mode: prescient` re-implements PRESCIENT's AutoGenerator and training loop. A reviewer may
reasonably ask for the published package itself, so this script trains it and evaluates the result
through exactly the same fate pipeline as every other model, making the number comparable with the
rest of Table 1.

Two compatibility notes, both verified rather than assumed:

* The package installs and runs under modern PyTorch. The torch 1.4.0 pin belongs to the old 0.0.x
  releases; 0.1.0 asks for torch>=1.5 and its model and Sinkhorn loss both run on torch 2.x. The
  `pykeops` dependency is not needed, because geomloss falls back to its tensorized backend.
* PRESCIENT's own `train_model.load_data` calls `torch.load(path)` without `weights_only=False`,
  which PyTorch >= 2.6 refuses for a file containing numpy arrays, and its `train_init` needs those
  arrays (`torch.from_numpy(np.exp(...))`). Rather than patch the package or weaken the export, we
  pass our own `init_task` to `prescient.train.run.run`, which is a documented argument of that
  function. PRESCIENT's model, loss and training loop are untouched: only the file read changes.

One difference from the paper to declare when reporting this: Yeo et al. ensemble predictions over
the last five saved epochs (2100-2500), whereas `OfficialPrescient.load` takes the final checkpoint
alone. That makes this run slightly noisier than theirs, not better, so it should not be presented
as a tuned reproduction of their number.

    pip install --no-deps prescient && pip install "geomloss==0.2.3" annoy pyreadr tqdm
    python scripts/16_prescient_official.py --config weinreb.yaml --root /kaggle/working --seeds 0 1 2
"""
import _common
import copy
import glob
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from cctempo.baselines.prescient_official import OfficialPrescient, export_prescient
from cctempo.evaluate.fate import fate_bias_from_counts, mc_fate_counts
from cctempo.evaluate.metrics import fate_metrics
from cctempo.runner import P, _eval_sets, classifier_for, load_dataset
from cctempo.utils import get_device, load_config


def build_args(data_path, out_dir, seed, epochs, pretrain_epochs, k_dim, layers, no_cuda):
    """PRESCIENT's CLI defaults, with the architecture the paper reports (2 x 400 units)."""
    return SimpleNamespace(
        no_cuda=no_cuda, gpu=0, out_dir=out_dir, seed=seed, data_path=data_path,
        weight_name="kegg-growth", loss="euclidean", k_dim=k_dim, activation="softplus",
        layers=layers, pretrain_epochs=pretrain_epochs, train_epochs=epochs, train_lr=0.01,
        train_dt=0.1, train_sd=0.5, train_tau=1e-6, train_batch=0.1, train_clip=0.25,
        save=max(1, epochs // 5), pretrain=True, train=True, config=None, weight="kegg-growth")


def make_init_task():
    """PRESCIENT's own train_init, with weights_only=False on the one torch.load it performs."""
    from prescient.commands.train_model import init_config

    def init_task(args):
        a = copy.copy(args)
        data_pt = torch.load(args.data_path, weights_only=False)
        x, y, weight = data_pt["xp"], data_pt["y"], data_pt["w"]
        if args.weight_name is not None:
            a.weight = args.weight_name
        name = "{weight}-{activation}_{layers}_{k_dim}-{train_tau}".format(**a.__dict__)
        a.out_dir = os.path.join(args.out_dir, name, f"seed_{a.seed}")
        config = init_config(a)
        config.x_dim = x[0].shape[-1]
        config.t = y[-1] - y[0]
        config.start_t = y[0]
        config.train_t = y[1:]
        y_start = y[config.start_t]
        y_ = [v for v in y if v > y_start]
        w_ = weight[config.start_t]
        w = {(y_start, yy): torch.from_numpy(np.exp((yy - y_start) * np.asarray(w_)))
             for yy in y_}
        return x, y, w, config

    return init_task


def main():
    ap = _common.parser(__doc__, "weinreb.yaml")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=2500, help="PRESCIENT's published setting")
    ap.add_argument("--pretrain-epochs", type=int, default=500)
    ap.add_argument("--k-dim", type=int, default=400, help="the paper reports 2 layers of 400 units")
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config(_common.cfg_path(args.config), args.set)
    dev = str(get_device(args.device))

    data = load_dataset(cfg, args.root)
    clf = classifier_for(cfg, data, args.root)
    ev = cfg["eval"]
    t0 = float(ev.get("start_time", data["times"][0]))
    t1 = float(ev.get("end_time", data["times"][-1]))
    pos, neg = ev["pos"], ev["neg"]

    work = P(cfg, "work", args.root)
    base = os.path.join(work, "prescient_official")
    os.makedirs(base, exist_ok=True)
    data_path = os.path.join(base, "data.pt")
    if not os.path.exists(data_path):
        export_prescient(data, data_path)
        print(f"[export] {data_path}")
    else:
        print(f"[export] reusing {data_path}")

    # prescient/train/__init__.py does `from .run import *`, so `prescient.train.run` is the
    # function, not the module; import it by name to avoid depending on which one wins.
    from prescient.train import run as prescient_train_run
    init_task = make_init_task()

    rows = []
    for seed in args.seeds:
        out_dir = os.path.join(base, f"s{seed}")
        a = build_args(data_path, out_dir, seed, args.epochs, args.pretrain_epochs,
                       args.k_dim, args.layers, no_cuda=(dev == "cpu"))
        name = "{weight}-{activation}_{layers}_{k_dim}-{train_tau}".format(**a.__dict__)
        run_dir = os.path.join(out_dir, name, f"seed_{seed}")
        if glob.glob(os.path.join(run_dir, "train.*.pt")):
            print(f"[seed {seed}] already trained, reusing {run_dir}")
        else:
            print(f"[seed {seed}] training official PRESCIENT ({args.epochs} epochs) -> {run_dir}")
            prescient_train_run(a, init_task)

        model = OfficialPrescient.load(run_dir, device=dev, sigma=cfg["model"].get("sigma", 0.5))
        model.eval()
        for cond, prog, target in _eval_sets(data, cfg):
            prog = np.asarray(prog)
            x_prog = data["x"][0][torch.from_numpy(prog)]
            counts = mc_fate_counts(model, x_prog, t0, t1, cfg["train"]["dt"], clf,
                                   n_copies=ev.get("n_copies", 2000),
                                   max_particles=ev.get("max_particles", 200_000),
                                   seed=seed, device=dev)
            fb, _ = fate_bias_from_counts(counts, clf, pos, neg)
            m = fate_metrics(fb, target)
            rows.append({"model": "PRESCIENT-official", "seed": seed, "condition": str(cond),
                         **{f"mc_{k}": v for k, v in m.items()}})
            print(f"[seed {seed}] cond={cond} PCC={m.get('pcc'):.4f} AUROC={m.get('auroc'):.4f}")

    out = P(cfg, "results", args.root)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "prescient_official_long.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"\n[saved] {path}")
    df = pd.DataFrame(rows)
    if len(df):
        print(f"[result] PRESCIENT-official PCC {df['mc_pcc'].mean():.4f} "
              f"+/- {df['mc_pcc'].std(ddof=1) if len(df) > 1 else 0:.4f} over {len(df)} run(s)")
        print("[compare] our re-implementation scores 0.4746 +/- 0.0150 (ten seeds); a close match "
              "supports using it as the baseline, a large gap needs explaining in the paper.")


if __name__ == "__main__":
    main()
