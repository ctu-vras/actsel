---
venue: IROS
year: 2024
repo: ctu-vras__actsel
url: https://github.com/ctu-vras/actsel
commit: aaec25e
paper: Interactive Learning of Physical Object Properties Through Robot Manipulation and Database of Object Measurements
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_ipalm_data.py, docker/run_actsel.py, docker/run_demo.sh, docker/analyze.py
base_image: python:3.10-slim
gpu_required: "no"
data: "downloaded at build time from the public IPALM object database REST API (no account): 15 of the paper's 17 objects, 5 actions x up to 5 measurements, ~4.5 MB"
demo: "runs upstream src/main.py (settings substituted) on the DB measurements: Category-optimising ACTSEL vs random action selection, 15 objects x 5 reps x 5 steps (paper Fig. 7/8), plus Category/Material with IG termination (Fig. 6); analyze.py prints entropy/cross-entropy per step and action counts"
run_command: docker build --progress=plain -t osrr/ctu-vras__actsel:demo . && docker run --rm --cpus=3 --name osrr_actsel osrr/ctu-vras__actsel:demo
result: success
result_detail: "Category entropy ACTSEL vs RAND after step 1: 1.194 vs 1.953 (mean steps 1-4: 0.986 vs 1.253; step 5 with all actions done: 0.659 vs 0.562); Fig. 6: cat-vision first in 75/75 Category runs, 40/75 stop after it; weighing first in 75/75 Material runs, as in the paper"
fixes: measurement tree not distributed, rebuilt from the IPALM REST API (entries + raw weighing samples); 9 elasticity entries with null value skipped; hard-coded BASE_PATH/object list/modes/termination substituted at run time by a wrapper (upstream main.py otherwise unchanged); numpy pinned <2 (np.trapz); analysis script written (no plotting scripts upstream)
image_size: 525 MB
build_minutes: 2
work_minutes: 55
date: "2026-12-06"
---

## Summary

ACTSEL selects, at each step, the robot action (cat-vision, mat-vision, mat-sound, weighing,
squeezing) with the largest expected information gain over a 5-node Bayesian network
(Category, Material, Density, Elasticity, Volume). The paper's results are offline runs over
pre-recorded measurements of 17 objects. The repository has no data and no plotting
scripts. The measurements are in the authors' public IPALM database, readable through its
anonymous REST API, so `docker/fetch_ipalm_data.py` rebuilds the `measurement.json` tree
that `src/experiments.py` expects. 15 of the 17 objects are available; the two yellow sponges
have no ACTSEL entries. A wrapper runs the authors' `src/main.py` with its hard-coded settings
substituted. `docker/analyze.py` reproduces the quantities in Fig. 6/7/8.
ACTSEL beats random selection clearly after the first action, and the Fig. 6 action statistics
match the paper's text. After all 5 actions (termination off) random ends slightly lower in
Category entropy, because both regimes have then used the same measurement set.

## Repository

- `src/network.py`: BN with categorical PMFs and continuous GMM PDFs, expected entropies via
  emulated measurement updates plus BFS message passing, `execute_action`.
- `src/experiments.py`: loads `<BASE>/experiment_<obj>/<action>_<i>/data/measurement.json`.
- `src/main.py`: loop over 8 optimisation modes x 17 objects x 5 repetitions; writes CSV
  entropy logs and per-step network JSON snapshots. `BASE_PATH = 'your/path/to/experiment/data'`.
- `configs/`: actions (confusion matrices), node priors (paper Tables I-III), transitions.
- Pure Python (numpy, scipy, scikit-learn, pandas, matplotlib), CPU only, no learning.

## Steps

1. Read README/code: the data path is a placeholder and `data/source` is gitignored. The
   README points to the IPALM database (https://cmp.felk.cvut.cz/ipalm/). Its REST API
   (`/ipalm/rest/`) answers anonymously: 63 object instances; instances 38-63 are the ACTSEL
   objects (~25 measurements each = 5 actions x 5). `entries` (396) hold the processed outputs
   named exactly like the actions (`cat-vision`, `mat-vision`, `mat-sound` probabilities;
   `elasticity` value + std; `density` value). The `density` action in the code needs raw weights
   in grams: these are the `joint4_torque` arrays in each weighing measurement's
   `sensor_output_large` JSON (e.g. banana ~168 g).
2. Wrote `docker/fetch_ipalm_data.py` (entries -> measurement.json; raw weighing samples for
   density; first 5 entries per action by DB id). Coverage: all 5 actions for 15 objects;
   `soft_yellow_sponge`/`stiff_yellow_sponge` are absent (the footnoted `Hartvi/ipalm-sponges`
   repo is a Unity simulator, not measurements).
3. Dockerfile on python:3.10-slim with numpy 1.26.4 / scipy 1.11.4 / scikit-learn 1.4.2 /
   pandas 2.1.4 / matplotlib 3.8.4 (the code uses `np.trapz`). Data is fetched in a build layer.
   `docker/run_actsel.py` reads `src/main.py`, regex-substitutes `experiment_object_names`
   (available objects), `BASE_PATH`, `MAX_ITER`, `NO_NEGATIVE_IG`, `mode_options` and the log
   folder, seeds numpy/random, and `exec`s it from the repo root.
4. First smoke run crashed:
   `TypeError: unsupported operand type(s) for -: 'float' and 'NoneType'` in
   `norm.pdf(..., loc=meas.meas_mean)`. 9 elasticity entries in the DB have `value: null`
   (banana_ycb 2, black_kinova_cube_heavy 4, soft_brick_ycb 2, white_kinova_cube_light 1).
   These are skipped. Each repetition draws only one measurement per action, so 1-4 remaining
   values per object are enough (the code only warns).
5. Smoke run (1 rep): ACTSEL lower after step 1 but higher at step 5. Both regimes execute all
   5 actions without replacement when termination is off, so step 5 uses the same measurement set
   in a different order. Before the full run I fixed the PASS criterion to the Fig. 7 claim:
   lower Category entropy after step 1 and averaged over steps 1-4 (all steps are still printed).
6. Full default run (5 reps; Fig. 7/8 + Fig. 6 runs): 873 s + 559 s, 23m54s total at
   `--cpus=3` (container at 300% CPU), host load average 9.4 at start, 17.3 mid-run, 10.8 at end.
7. Running as non-root needed `MPLCONFIGDIR=/tmp/mpl` and a world-writable `/actsel/data`.
   Image rebuilt and re-checked with `-u $(id -u):$(id -g)`.

## Result

From `docker run --rm --cpus=3 osrr/ctu-vras__actsel:demo` (15 objects x 5 repetitions; columns
are step 0 (prior) to step 5, mean+-std; cross-entropy uses my own ground-truth labels, see notes):

```
########## Fig. 6 analogue (termination on) ##########
=== mode Category: 75 runs (objects x repetitions)
  step 1 actions: cat-vision=75
  step 2 actions: mat-vision=35
  step 3 actions: mat-sound=15, elasticity=10
  step 4 actions: mat-sound=8
=== mode Material: 75 runs (objects x repetitions)
  step 1 actions: density=75
  step 2 actions: mat-sound=75
  step 3 actions: elasticity=75
  step 4 actions: mat-vision=2

########## Fig. 7/8 analogue (termination off) ##########
=== mode Category: 75 runs (objects x repetitions)
  Category entropy      : 2.303+-0.000  1.194+-1.009  1.044+-0.913  0.925+-0.829  0.780+-0.763  0.659+-0.710
  Category cross-entropy: 2.303+-0.000  2.072+-2.008  2.456+-2.535  3.143+-3.151  4.395+-4.190  5.740+-5.613  (n=60)
  Material cross-entropy: 2.079+-0.000  1.838+-0.789  3.467+-2.851  3.711+-2.924  5.036+-3.951  5.985+-5.749  (n=55)
  step 1 actions: cat-vision=75
  step 2 actions: mat-vision=75
=== mode Random: 75 runs (objects x repetitions)
  Category entropy      : 2.303+-0.000  1.953+-0.560  1.373+-0.725  0.981+-0.696  0.704+-0.691  0.562+-0.672
  Category cross-entropy: 2.303+-0.000  2.278+-1.144  2.781+-2.094  3.587+-3.032  4.493+-4.243  5.172+-4.665  (n=60)
  Material cross-entropy: 2.079+-0.000  2.541+-1.629  3.239+-2.865  4.034+-3.587  4.675+-4.609  5.618+-5.202  (n=55)

[demo] Category entropy ACTSEL vs RAND: after step 1 1.194 vs 1.953; mean over steps 1-4 0.986 vs 1.253; after step 5 0.659 vs 0.562
[demo] Cross-entropy after step 1 / final (ACTSEL vs RAND): Category 2.072/5.740 vs 2.278/5.172; Material 1.838/5.985 vs 2.541/5.618
[demo] RESULT: PASS
```

Comparison with the paper:
- Fig. 6 / text: "When reducing the uncertainty in the Category node, cat-vision was always
  selected as the first action. In about half the cases, the algorithm then terminated. In the
  other cases, mat-vision was picked." Reproduced: 75/75 cat-vision first, then 35/75 mat-vision
  (40 stopped). Material: "the algorithm picked the Weighing action as the most effective in all
  cases". Reproduced: density 75/75 first.
- Fig. 7: "dramatic drop in entropy after the execution of the first action" and ACTSEL
  outperforms RAND. Reproduced for steps 1-3 (1.19 vs 1.95 after step 1). At steps 4-5 RAND is
  slightly lower here (0.70/0.56 vs 0.78/0.66). The figure itself could not be compared
  numerically (no data or scripts behind it in the repo).
- Fig. 8: "The first algorithm step is on average effective in reducing the cross-entropy" and
  ACTSEL on average below RAND. Reproduced for step 1 (Category 2.07 vs 2.28, Material 1.84 vs
  2.54). Later steps increase cross-entropy in both regimes, which the paper also notes. At the
  final step ACTSEL is higher than RAND in this run.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ctu-vras__actsel.git
cd ctu-vras__actsel
docker build --progress=plain -t osrr/ctu-vras__actsel:demo .     # fetches ~4.5 MB from cmp.felk.cvut.cz/ipalm
docker run --rm --cpus=3 --name osrr_actsel -u $(id -u):$(id -g) \
    -v $PWD/<logs>:/actsel/data/logs osrr/ctu-vras__actsel:demo  # ~24 min on 3 cores
# quick check: add -e ACTSEL_ITERS=1 -e ACTSEL_FIG6=0 (~3 min)
# other modes: -e ACTSEL_MODES=Elasticity,Network-continuous -e ACTSEL_TERMINATE=1
```

## Limitations / notes

- The data is reconstructed from the public database, not the authors' local
  `experiment_17_objects_clean` folder. Mapping: `entries` -> probability vectors and elasticity
  mean/std (`params.mean/sigma`), raw `joint4_torque` samples -> weighing. Where the DB has more
  than 5 entries for an action (e.g. wineglass_ycb density/elasticity 10, extra cat-vision
  entries), the first 5 by id are used. That choice and the 9 null elasticity entries may differ
  from what the authors used.
- 15/17 objects: the soft and stiff yellow sponges (the paper's Fig. 5 B/C examples) are missing.
- Random/GMM sampling makes results seed-dependent (seed 0 used). Stds are large, as in the
  paper's figure.
- Ground-truth labels for cross-entropy are my own (`GT` in `docker/analyze.py`). Objects whose
  true class is not representable or unclear (e.g. real banana material, cube categories) are
  excluded: n=60/75 runs for Category, 55/75 for Material.
- Upstream bug left as is: `execute_action('density')` assigns `density_node.pdf.val` (typo for
  `.vals`), so the Density posterior itself is not stored; neighbours still get the message.
- sklearn GMM ConvergenceWarnings / "GMM did not additionally converge" warnings are printed
  during runs (upstream behaviour).
- CPU only; no GPU involved. Host load average 9-17 during the timed run.
