#!/usr/bin/env python3
"""Verify the complete export and join equivalent two/three-head controls."""
import csv
from collections import Counter
import json
from pathlib import Path
import sys

from run import save

KEY = ("name", "seed", "split_seed", "phase")


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def key(row):
    return tuple(row[k] for k in KEY)


def heads(summary, path):
    by_name = {r["name"]: r for r in summary if r["valid"] == "5"}
    results = []
    for row in by_name.values():
        if row["heads"] != "2" or row["name"].startswith("ordinal-"):
            continue
        if row["kind"] == "graph":
            name = row["name"].rsplit("-", 2)[0] + f'-3-{row["mask"]}'
        elif row["mask"] == "15":
            name = f'ff-{row["width"]}-0'
        else:
            name = row["name"].rsplit("-", 1)[0] + "-3"
        if name in by_name:
            three = by_name[name]
            result = dict(mask=row["mask"], family=row["family"], two=row["name"], three=name)
            for field in ("parameters", "validation_accuracy", "validation_loss",
                          "inference_us", "inference_bytes"):
                result[field + "_two"] = row[field]
                result[field + "_three"] = three[field]
            results.append(result)
    save(path, results)


def lifetimes(manifest, path):
    lifetime_rows = []
    peaks = {}
    first_node = 44

    for graph in manifest:
        nodes = graph["nodes"]
        end = [0] * len(nodes)
        degree = [1] * 4 + [0] * (first_node - 4)
        for position, row in enumerate(nodes):
            a, b, c = row
            degree.append(max(degree[a] + degree[b], degree[c]))
            for operand in row:
                if operand >= first_node:
                    assert operand - first_node < position
                    end[operand - first_node] = position
        for operand in graph["outputs"]:
            if operand >= first_node:
                end[operand - first_node] = len(nodes)
        if graph["family"] in ("affine", "ablation"):
            assert all(degree[o] <= 1 for o in graph["outputs"])

        free_after = []
        for index, last in enumerate(end):
            assert last > index
            slot = next((i for i, t in enumerate(free_after) if t <= index), len(free_after))
            if slot == len(free_after):
                free_after.append(last)
            else:
                free_after[slot] = last
            lifetime_rows.append(dict(name=graph["name"], node=index, start=index,
                                      last_read=last, duration=last-index, slot=slot))
        peaks[graph["name"]] = len(free_after)

    save(path, lifetime_rows)
    return peaks


def verify(out):
    manifest = json.loads((out / "graph-configurations.json").read_text())
    graph_data = {r["name"]: r for r in manifest}
    peaks = lifetimes(manifest, out / "node-lifetimes.csv")
    runs = list(rows(out / "runs.csv"))
    keys = {key(r) for r in runs}
    assert len(keys) == len(runs)
    assert sum(r["phase"] == "validation" for r in runs) == 2285
    assert all(not r["test_accuracy"] for r in runs
               if r["phase"] in ("validation", "ablation-validation"))
    locked = {r["name"] for r in rows(out / "selection-lock.csv")}
    assert {r["name"] for r in runs if r["phase"] == "test"} == locked
    for run in runs:
        if run["status"] != "ok":
            assert run["failure_reason"]
            continue
        if run["kind"] == "graph":
            graph = graph_data[run["name"]]
            assert int(run["parameters"]) == len(graph["initial"]) <= 32
            assert int(run["math_fma"]) == len(graph["nodes"]) == int(run["nodes"])
            assert int(run["structural_features"]) == graph["mask"] == int(run["mask"])
            assert int(run["matched_samples"]) == (150 if run["phase"] in ("test", "robustness")
                                                  else 120)
            assert int(run["operand_edges_with_outputs"]) == 3*len(graph["nodes"]) + 3
            assert int(run["live_slots"]) == peaks[run["name"]]
            assert float(run["max_logit_difference"]) <= 1e-3
    for file in ("training-trace", "numerical-stability", "inference-latency"):
        counts = Counter(key(row) for row in rows(out / (file+".csv")))
        assert counts.keys() <= keys
        for r in runs:
            if r["status"] == "ok" and r["phase"] in ("validation", "ablation-validation"):
                n = (60 if r["kind"] == "graph" else 30) if file == "inference-latency" else 1000
                assert counts[key(r)] == n, (file, key(r), counts[key(r)])
    summary = list(rows(out / "summary.csv"))
    assert len(summary) == 457
    for row in rows(out / "minimum-configurations.csv"):
        if row["reached"] == "1":
            t = row["threshold"]
            assert row["valid"] == "5" and int(row["seeds_at_" + t]) >= 4
            assert 100 * float(row["validation_accuracy"]) + 1e-7 >= int(t)
    heads(summary, out / "head-comparisons.csv")
    print(f"Ověřeno {len(runs)} běhů, {len(summary)} konfigurací a návaznost exportů.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
