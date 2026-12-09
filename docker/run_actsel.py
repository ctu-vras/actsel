#!/usr/bin/env python3
"""Run upstream src/main.py unchanged except for its hard-coded settings.

main.py has BASE_PATH='your/path/to/experiment/data', a fixed object list,
all 8 optimisation modes and NO_NEGATIVE_IG=True. This wrapper reads it,
substitutes those assignments from environment variables and executes it
(from the repo root, with src/ on sys.path), so the algorithm code is the
authors' own.

Env:
  ACTSEL_DATA     measurement tree (default data/source/experiment_17_objects_clean)
  ACTSEL_MODES    comma list from Category,Material,Density,Elasticity,Volume,
                  Network-continuous,Network-categorical,Random  (default Category,Random = paper Fig. 7/8)
  ACTSEL_ITERS    repetitions per object (default 5, as in the paper)
  ACTSEL_TERMINATE 1 = stop when no action has positive expected IG (paper Fig. 6),
                   0 = always run all 5 actions (paper Fig. 7/8; default)
  ACTSEL_SEED     RNG seed (default 0)
  ACTSEL_LOGDIR   output folder (default data/logs/<run>)
"""
import os, re, sys, random, io, contextlib
import numpy as np

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(repo)
sys.path.insert(0, os.path.join(repo, "src"))

data = os.environ.get("ACTSEL_DATA", "data/source/experiment_17_objects_clean")
modes = os.environ.get("ACTSEL_MODES", "Category,Random").split(",")
iters = int(os.environ.get("ACTSEL_ITERS", "5"))
term = os.environ.get("ACTSEL_TERMINATE", "0") == "1"
seed = int(os.environ.get("ACTSEL_SEED", "0"))
logdir = os.environ.get("ACTSEL_LOGDIR", "data/logs/run")

import shutil
if os.path.isdir(logdir):
    shutil.rmtree(logdir)  # avoid mixing with logs of an earlier run
src = open("src/main.py").read()
names = re.findall(r'"(experiment_[a-z_]+)"', src.split("action_to_node")[0])
avail = [n for n in names if os.path.isdir(os.path.join(data, n))]
missing = [n for n in names if n not in avail]
print(f"[run] objects available: {len(avail)}/{len(names)}; missing: {missing}", flush=True)
print(f"[run] modes={modes} iters={iters} terminate={term} seed={seed} logdir={logdir}", flush=True)

def sub(pattern, repl, s):
    s2, n = re.subn(pattern, repl, s, count=1, flags=re.S)
    assert n == 1, pattern
    return s2

src = sub(r"experiment_object_names = \[.*?\]", "experiment_object_names = " + repr(avail), src)
src = sub(r"BASE_PATH = .*?\n", f"BASE_PATH = {data!r}\n", src)
src = sub(r"MAX_ITER = .*?\n", f"MAX_ITER = {iters}\n", src)
src = sub(r"NO_NEGATIVE_IG = .*?\n", f"NO_NEGATIVE_IG = {term}\n", src)
src = sub(r"mode_options = \[.*?\]", "mode_options = " + repr(modes), src)
src = sub(r"mother_folder = .*?\n", f"mother_folder = {logdir!r}\n", src)

random.seed(seed); np.random.seed(seed)
quiet = os.environ.get("ACTSEL_QUIET", "1") == "1"
log = open(os.path.join("/tmp", "actsel_main_stdout.log"), "w")
ctx = contextlib.redirect_stdout(log) if quiet else contextlib.nullcontext()
with ctx:
    exec(compile(src, "src/main.py (patched settings)", "exec"), {"__name__": "__main__"})
print(f"[run] main.py finished; logs in {logdir} (stdout in /tmp/actsel_main_stdout.log)", flush=True)
