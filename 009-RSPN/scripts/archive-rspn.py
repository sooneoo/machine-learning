#!/usr/bin/env python3
"""Archive measured RSPN results, verify ZIP before publishing."""
from pathlib import Path
import sys
import zipfile

root=Path(__file__).resolve().parents[1]
results=Path(sys.argv[1])
archive=root/"009-RSPN-vysledky.zip"
temporary=archive.with_suffix(".tmp")
with zipfile.ZipFile(temporary,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for source in sorted(results.rglob("*")):
        if source.is_file():
            z.write(source,Path("results")/source.relative_to(results))
    for source in sorted((root/"spec").glob("*")):
        if source.is_file(): z.write(source,Path("spec")/source.name)
    z.write(root/"README.md","README.md")
    manifest=results.parent/"manifest.json"
    if manifest.exists(): z.write(manifest,"manifest.json")
with zipfile.ZipFile(temporary) as z:
    if z.testzip() is not None: raise ValueError("Invalid archive")
temporary.replace(archive)
print(archive)
