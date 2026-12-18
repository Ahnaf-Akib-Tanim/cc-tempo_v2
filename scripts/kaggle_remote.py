"""Drive the Kaggle runner notebook from the laptop (Kaggle CLI >= 2.2): start a stage, watch it, fetch results.

One-time:  pip install kaggle  ->  kaggle auth login  ->  python scripts/kaggle_remote.py init --user <kaggle-username>

    python scripts/kaggle_remote.py run G2+WD              # GPU T4 x2, Internet on; attaches the previous version
    python scripts/kaggle_remote.py run A --cpu            # data stages need no GPU
    python scripts/kaggle_remote.py run D --attach someone/cctempo-runner   # also restore another (shared) notebook's work/
    python scripts/kaggle_remote.py status
    python scripts/kaggle_remote.py wait                   # poll every 5 min until the version finishes
    python scripts/kaggle_remote.py fetch                  # download outputs + log, unzip cct_outputs.zip into the repo

The notebook itself clones the code from GitHub (cell 3), so push your commits before `run`.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(REPO, "kaggle", "cctempo_kaggle_runner.ipynb")
CFG = os.path.join(REPO, "kaggle", "remote.json")
BUILD = os.path.join(REPO, "kaggle", ".build")
OUT = os.path.join(REPO, "kaggle", "out")


def sh(cmd, check=True, capture=False):
    print("$", " ".join(cmd))
    r = subprocess.run(cmd, text=True, capture_output=capture)
    if capture:
        print((r.stdout or "") + (r.stderr or ""))
    if check and r.returncode != 0:
        sys.exit(f"command failed ({r.returncode})")
    return r


def cfg():
    if not os.path.exists(CFG):
        sys.exit("run `python scripts/kaggle_remote.py init --user <kaggle-username>` first")
    with open(CFG) as f:
        return json.load(f)


def kid(c):
    return f"{c['user']}/{c['slug']}"


def exists(c):
    r = subprocess.run(["kaggle", "kernels", "status", kid(c)], text=True, capture_output=True)
    return r.returncode == 0 and "404" not in (r.stdout + r.stderr)


def cmd_init(a):
    c = {"user": a.user, "slug": a.slug, "attach": a.attach or []}
    with open(CFG, "w") as f:
        json.dump(c, f, indent=1)
    print("saved", CFG, c)


def cmd_run(a):
    c = cfg()
    with open(NB, encoding="utf-8") as f:
        nb = json.load(f)
    cell = next(x for x in nb["cells"] if x["cell_type"] == "code" and "STAGE =" in "".join(x["source"]))
    src = "".join(cell["source"]).splitlines(keepends=True)
    src = [f"STAGE = {a.stage!r}      # set by scripts/kaggle_remote.py\n" if ln.startswith("STAGE =") else ln for ln in src]
    src = [f"EXTRA_SET = {a.set or []!r}\n" if ln.startswith("EXTRA_SET =") else ln for ln in src]
    cell["source"] = src
    shutil.rmtree(BUILD, ignore_errors=True)
    os.makedirs(BUILD)
    with open(os.path.join(BUILD, "cctempo_kaggle_runner.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    sources = list(dict.fromkeys((c.get("attach") or []) + (a.attach or [])))
    if not a.fresh and exists(c):
        sources.insert(0, kid(c))   # restore work/ from this notebook's latest version
    meta = {"id": kid(c), "title": c["slug"], "code_file": "cctempo_kaggle_runner.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": not a.cpu, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": sources,
            "model_sources": []}
    with open(os.path.join(BUILD, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("STAGE", a.stage, "| GPU", not a.cpu, "| inputs", sources or "none")
    git = subprocess.run(["git", "-C", REPO, "status", "-sb"], text=True, capture_output=True).stdout.splitlines()
    if git and ("ahead" in git[0] or len(git) > 1):
        print("!! local commits/changes not on GitHub; the notebook clones GitHub:", git[0])
    cmd = ["kaggle", "kernels", "push", "-p", BUILD]
    if not a.cpu:
        cmd += ["--accelerator", "NvidiaTeslaT4"]
    sh(cmd)


def cmd_status(a):
    sh(["kaggle", "kernels", "status", kid(cfg())], check=False)


def cmd_wait(a):
    c = cfg()
    while True:
        r = subprocess.run(["kaggle", "kernels", "status", kid(c)], text=True, capture_output=True)
        s = (r.stdout + r.stderr).strip()
        print(time.strftime("%H:%M"), s)
        if any(k in s.lower() for k in ("complete", "error", "cancel")):
            return
        time.sleep(a.every)


def cmd_fetch(a):
    c = cfg()
    dest = os.path.join(OUT, time.strftime("%Y%m%d_%H%M"))
    os.makedirs(dest, exist_ok=True)
    sh(["kaggle", "kernels", "output", kid(c), "-p", dest, "-o", "--file-pattern", r"(cct_outputs\.zip|.*\.log|.*\.txt)$"],
       check=False)
    z = os.path.join(dest, "cct_outputs.zip")
    if os.path.exists(z):
        with zipfile.ZipFile(z) as f:
            f.extractall(REPO)
        print("unzipped", z, "into", REPO)
    else:
        print("no cct_outputs.zip in the output; files:", os.listdir(dest))


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sp = p.add_subparsers(dest="cmd", required=True)
q = sp.add_parser("init")
q.add_argument("--user", required=True)
q.add_argument("--slug", default="cctempo-runner")
q.add_argument("--attach", nargs="*", help="other notebooks <owner>/<slug> whose work/ to restore on every run")
q = sp.add_parser("run")
q.add_argument("stage")
q.add_argument("--cpu", action="store_true", help="no accelerator (stages A, F1, G1)")
q.add_argument("--attach", nargs="*", help="extra notebooks <owner>/<slug> to attach for this run")
q.add_argument("--fresh", action="store_true", help="do not attach this notebook's previous version")
q.add_argument("--set", nargs="*", help="EXTRA_SET config overrides")
sp.add_parser("status")
q = sp.add_parser("wait")
q.add_argument("--every", type=int, default=300)
sp.add_parser("fetch")
a = p.parse_args()
{"init": cmd_init, "run": cmd_run, "status": cmd_status, "wait": cmd_wait, "fetch": cmd_fetch}[a.cmd](a)
