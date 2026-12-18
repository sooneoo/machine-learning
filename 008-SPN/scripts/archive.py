#!/usr/bin/env python3
"""Archive the complete experiment outputs, without raw Iris data or binaries."""
from pathlib import Path
import sys
import zipfile

root = Path(__file__).resolve().parents[1]
results = Path(sys.argv[1])
archive = root/"008-SPN-vysledky.zip"
temporary = archive.with_suffix(".tmp")
with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED,
                     compresslevel=6) as output:
    for source in sorted(results.rglob("*")):
        if source.is_file():
            output.write(source, Path("results")/source.relative_to(results))
    for source in sorted((root/"spec").glob("*")):
        if source.is_file():
            output.write(source, Path("spec")/source.name)
    output.write(root/"README.md", "README.md")
with zipfile.ZipFile(temporary) as output:
    if output.testzip() is not None:
        raise ValueError("Invalid archive")
temporary.replace(archive)
print(archive)
