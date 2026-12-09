#!/usr/bin/env python3
"""Summarise ACTSEL logs like the paper's Fig. 6/7/8.

For each mode folder under LOGDIR:
  * Category / Material entropy before the first action and after each step,
    averaged over objects x repetitions (paper Fig. 7),
  * cross-entropy -log p(true label) of Category / Material after each step
    (paper Fig. 8) using the ground-truth labels below (our labelling; objects
    whose label is not among the network's classes are skipped),
  * action counts per step (paper Fig. 6).
Prints PASS if ACTSEL(Category) has lower mean Category entropy than Random
after step 1 and averaged over steps 1-4 (paper Fig. 7 claim; at step 5 both
have executed all five actions).
"""
import glob, json, os, sys, collections
import numpy as np

CAT = ["bottle", "bowl", "box", "can", "dice", "fruit", "mug", "plate", "sodacan", "wineglass"]
MAT = ["ceramic", "glass", "metal", "soft-plastic", "hard-plastic", "wood", "paper", "foam"]
# (category, material) ground truth; None = not representable / unsure
GT = {
    "banana": ("fruit", None), "banana_ycb": ("fruit", "hard-plastic"),
    "black_kinova_cube_heavy": ("dice", None), "ceramic_mug": ("mug", "ceramic"),
    "cracker_box_ycb": ("box", "paper"), "enamel_mug_ycb": ("mug", "metal"),
    "plastic_cup_ycb": (None, "hard-plastic"), "soft_brick_ycb": (None, "foam"),
    "soft_yellow_sponge": (None, "foam"), "stiff_yellow_sponge": (None, "foam"),
    "strawberry_fake": ("fruit", None), "strawberry_ycb": ("fruit", "hard-plastic"),
    "white_kinova_cube_light": ("dice", None), "white_tile": (None, "ceramic"),
    "wineglass": ("wineglass", "glass"), "wineglass_ycb": ("wineglass", "hard-plastic"),
    "wooden_box_ycb": ("box", "wood"),
}
NSTEP = 5


def ent(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def node(net, name):
    return [n for n in net["nodes"] if n["name"] == name][0]


def analyze_mode(mdir):
    H = {"Category": collections.defaultdict(list), "Material": collections.defaultdict(list)}
    X = {"Category": collections.defaultdict(list), "Material": collections.defaultdict(list)}
    counts = collections.defaultdict(collections.Counter)
    runs = 0
    for exp in sorted(glob.glob(os.path.join(mdir, "exp_*"))):
        info = glob.glob(os.path.join(exp, "*_experiment_info.json"))
        if not info:
            continue
        info = json.load(open(info[0]))
        obj = info["object_name"]
        for it, itinfo in enumerate(info["iters"]):
            runs += 1
            for s, a in enumerate(itinfo["taken_actions"]):
                counts[s][a] += 1
            ndir = os.path.join(exp, "network", f"iter_{it}")
            nets = [json.load(open(os.path.join(ndir, "before_0.json")))]
            for s in range(NSTEP):
                f = os.path.join(ndir, f"after_{s}.json")
                if not os.path.exists(f):
                    break
                nets.append(json.load(open(f)))
            for s, net in enumerate(nets):
                for nn, names, gi in (("Category", CAT, 0), ("Material", MAT, 1)):
                    pmf = np.asarray(node(net, nn)["pmf"], float)
                    H[nn][s].append(ent(pmf))
                    lab = GT.get(obj, (None, None))[gi]
                    if lab is not None:
                        X[nn][s].append(float(-np.log(max(pmf[names.index(lab)], 1e-12))))
    return runs, H, X, counts


def fmt(d):
    return "  ".join(f"{np.mean(d[s]):.3f}+-{np.std(d[s]):.3f}" for s in sorted(d))


def main(logdir):
    res = {}
    for mdir in sorted(glob.glob(os.path.join(logdir, "*"))):
        if not os.path.isdir(mdir):
            continue
        mode = os.path.basename(mdir)
        runs, H, X, counts = analyze_mode(mdir)
        res[mode] = (H, X)
        print(f"\n=== mode {mode}: {runs} runs (objects x repetitions)")
        print("  columns: step0 (prior) .. step5, mean+-std")
        for nn in ("Category", "Material"):
            print(f"  {nn:8s} entropy      : {fmt(H[nn])}")
            print(f"  {nn:8s} cross-entropy: {fmt(X[nn])}  (n={len(X[nn][0])})")
        for s in sorted(counts):
            print(f"  step {s+1} actions: " + ", ".join(f"{a}={c}" for a, c in counts[s].most_common()))
    if "Category" in res and "Random" in res:
        a = res["Category"][0]["Category"]; r = res["Random"][0]["Category"]
        last = max(set(a) & set(r))
        a1, r1, a5, r5 = np.mean(a[1]), np.mean(r[1]), np.mean(a[last]), np.mean(r[last])
        # With termination off both regimes execute all 5 actions (without
        # replacement), so the final step uses the same measurement set; the
        # selection strategy shows in the intermediate steps (paper Fig. 7).
        steps = [s for s in range(1, last) if s in a and s in r]
        am = np.mean([np.mean(a[s]) for s in steps]); rm = np.mean([np.mean(r[s]) for s in steps])
        ok = a1 < r1 and am < rm
        print(f"\n[demo] Category entropy ACTSEL vs RAND: after step 1 {a1:.3f} vs {r1:.3f}; "
              f"mean over steps 1-{last-1} {am:.3f} vs {rm:.3f}; after step {last} {a5:.3f} vs {r5:.3f}")
        xa = res["Category"][1]; xr = res["Random"][1]
        print("[demo] Cross-entropy after step 1 / final (ACTSEL vs RAND): "
              f"Category {np.mean(xa['Category'][1]):.3f}/{np.mean(xa['Category'][last]):.3f} vs "
              f"{np.mean(xr['Category'][1]):.3f}/{np.mean(xr['Category'][last]):.3f}; "
              f"Material {np.mean(xa['Material'][1]):.3f}/{np.mean(xa['Material'][last]):.3f} vs "
              f"{np.mean(xr['Material'][1]):.3f}/{np.mean(xr['Material'][last]):.3f}")
        print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    print("[demo] RESULT: DONE (no Category+Random pair to compare)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
