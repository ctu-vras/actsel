#!/usr/bin/env python3
"""Rebuild the ACTSEL measurement tree from the public IPALM object database.

The paper's offline experiments read
  <BASE>/experiment_<object>/<action>_<i>/data/measurement.json   (i = 0..4)
which is not distributed with the repository. The same measurements are
published in the IPALM database (https://cmp.felk.cvut.cz/ipalm/, CC-BY 4.0)
and are readable through its anonymous REST API (no account needed):
  * entries        -> processed outputs per measurement
                      (cat-vision / mat-vision / mat-sound probabilities,
                       elasticity mean + std)
  * sensor_outputs -> raw weighing samples (joint4_torque, in grams) used by
                      the 'density' action.
This script converts them to the measurement.json format expected by
src/experiments.py. Only the first 5 measurements (by DB id) of each action
are kept, as the code reads indices 0..4; entries
with null values (9 failed elasticity fits) are skipped.
"""
import json, os, sys, time, urllib.request, collections

API = "https://cmp.felk.cvut.cz/ipalm/rest"
ACTIONS = ["mat-vision", "mat-sound", "cat-vision", "density", "elasticity"]


def get(url, tries=5):
    if "format=json" not in url:
        url += ("&" if "?" in url else "?") + "format=json"
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # network hiccup: retry
            if t == tries - 1:
                raise
            time.sleep(2 + 3 * t)


def get_all(endpoint):
    url, out = f"{API}/{endpoint}/?format=json", []
    while url:
        d = get(url)
        out += d["results"]
        url = d["next"]
    return out


def mid(url):
    return int(url.rstrip("/").split("?")[0].rstrip("/").split("/")[-1])


def main(base):
    objs = get_all("object_instances")
    entries = get_all("entries")
    m2obj = {}
    for o in objs:
        for m in o["measurements"]:
            m2obj[mid(m)] = o["common_name"]
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in entries:
        if not e["measurement"] or e["name"] not in ACTIONS:
            continue
        if e["type"] not in ("categorical", "continuous"):
            continue
        if not e["property_element"] or any(p["value"] is None for p in e["property_element"]):
            continue  # e.g. failed squeeze fits stored with value=null
        m = mid(e["measurement"])
        per[m2obj.get(m, "?")][e["name"]].append((m, e))

    summary = {}
    for obj, acts in sorted(per.items()):
        if obj == "?":
            continue
        counts = {}
        for action in ACTIONS:
            lst = sorted(acts.get(action, []), key=lambda x: x[0])[:5]
            counts[action] = len(lst)
            for i, (m, e) in enumerate(lst):
                pe = {p["name"]: p for p in e["property_element"]}
                if action in ("mat-vision", "cat-vision"):
                    data = {"meas_prop": action,
                            "values": {"prediction": {k: p["value"] for k, p in pe.items()}}}
                elif action == "mat-sound":
                    data = {"meas_prop": action, "values": {k: p["value"] for k, p in pe.items()}}
                elif action == "elasticity":
                    p = pe["elasticity"]
                    data = {"meas_prop": action, "params": {"mean": p["value"], "sigma": p["std"]}}
                elif action == "density":
                    meas = get(f"{API}/measurements/{m}/")
                    samples = None
                    for so in meas["sensor_outputs"]:
                        src = so.get("sensor_output_large")
                        raw = get(src) if src else (json.loads(so["sensor_output"]) if so.get("sensor_output") else None)
                        if isinstance(raw, dict) and "joint4_torque" in raw:
                            samples = raw["joint4_torque"]
                            break
                    if samples is None:
                        print(f"[fetch] WARN no weighing samples for {obj} measurement {m}")
                        continue
                    data = {"meas_prop": action, "values": {"arm": {"joint4_torque": samples}},
                            "db_entry": {"density": pe["density"]["value"]}}
                data["db_measurement_id"] = m
                d = os.path.join(base, f"experiment_{obj}", f"{action}_{i}", "data")
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "measurement.json"), "w") as f:
                    json.dump(data, f)
        summary[obj] = counts
        print(f"[fetch] {obj:28s} " + " ".join(f"{a}={c}" for a, c in counts.items()))
    with open(os.path.join(base, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[fetch] {len(summary)} objects written to {base}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/source/experiment_17_objects_clean")
