#!/usr/bin/env python3
"""Verify a repeated primary run including every accepted graph snapshot."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

binary, data, results = map(Path, sys.argv[1:4])
original = results/"raw"/"full-42-51-validation.log"
graphs = results/"graphs"/"full-42-51-validation"


def numerical(text):
    rows = []
    for tag,*fields in csv.reader(text.splitlines()):
        if tag == "candidate":
            # CPU and elapsed times vary independently of the numerical state.
            rows.append((tag, *fields[:17], *fields[19:]))
        elif tag == "epoch":
            rows.append((tag, *fields[:3], *fields[5:]))
        elif tag in ("selected","quality","sensitivity","spn_layout"):
            rows.append((tag,*fields))
    return rows


with tempfile.TemporaryDirectory(dir=results.parent) as temp:
    path=Path(temp)
    text=subprocess.check_output([binary,"--spn","full","42","51",data,path,
                                  "32","10","1","bias"],text=True)
    assert numerical(text)==numerical(original.read_text()), "Numerical replay differs"
    names=sorted(p.name for p in graphs.glob("*.graph"))
    for name in names:
        assert (graphs/name).read_bytes()==(path/name).read_bytes(), name
with (results/"reproducibility.csv").open("w",newline="") as file:
    writer=csv.writer(file)
    writer.writerow(["name","seed","split_seed","numeric_replay","byte_identical_snapshots"])
    writer.writerow(["full",42,51,True,len(names)])
print(f"Numerical replay and {len(names)} snapshots match")
