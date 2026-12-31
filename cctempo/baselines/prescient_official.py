"""Optional: run the *official* PRESCIENT package on our data and evaluate it with our code.

Our `mode: prescient` re-implements PRESCIENT's AutoGenerator and training loop with the same
defaults. Reviewers may still ask for the official package, so:
  1. export_prescient(data, path)        -> PRESCIENT-format data.pt
  2. `prescient train_model -i path --out_dir DIR --weight_name kegg-growth --seed S`
  3. OfficialPrescient.load(DIR)         -> wrapper usable by mc_fate_counts / pathint
UNTESTED against every PRESCIENT version: if its internals changed, adapt `load`.
"""
import glob
import os
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


def export_prescient(data, path):
    """Write a PRESCIENT-format data.pt.

    `y` must be a sorted list of *integer* time indices, not the real times. PRESCIENT's
    `train_model.train_init` does `y_start = y[config.start_t]` with `config.start_t = y[0]`, so it
    indexes the list with its own first element; real times such as 2.0 raise TypeError there. Its
    own `process_data` writes `y = sorted(unique(tps.astype(int)))`, which we match. The real times
    are kept in `times` for reference only.
    """
    xp = [x.numpy() for x in data["x"]]
    y = list(range(len(data["times"])))
    torch.save({"xp": [torch.from_numpy(x) for x in xp], "x": [torch.from_numpy(x) for x in xp],
                "xu": [torch.zeros(x.shape[0], 2) for x in xp], "y": y,
                "w": [g.numpy() for g in data["growth"]], "celltype": np.concatenate(data["celltype"]),
                "genes": data["genes"], "times": [float(t) for t in data["times"]],
                "tps": np.concatenate([[i] * len(x) for i, x in enumerate(xp)])}, path)


class OfficialPrescient(nn.Module):
    """Adapter exposing the CCTempo interface (step / drift / uses_field / sigma)."""

    uses_field = False
    mode = "prescient"
    K = 0

    def __init__(self, net, sigma=0.5):
        super().__init__()
        self.net, self.sigma = net, sigma

    @classmethod
    def load(cls, run_dir, device="cpu", sigma=0.5):
        from prescient.train.model import AutoGenerator
        cfg = SimpleNamespace(**torch.load(os.path.join(run_dir, "config.pt"), weights_only=False))
        net = AutoGenerator(cfg)
        ck = sorted(glob.glob(os.path.join(run_dir, "train.*.pt")))[-1]
        net.load_state_dict(torch.load(ck, map_location=device, weights_only=False)["model_state_dict"])
        return cls(net.to(device), sigma)

    def drift(self, x, y=None, field=None, create_graph=False):
        with torch.enable_grad():
            v = self.net._drift(x.detach().requires_grad_(True))
        return v.detach(), None

    def step(self, x, y, field, dt, z, create_graph=False):
        return self.net._step(x, dt=dt, z=z * self.sigma).detach(), y
