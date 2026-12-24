"""usage: compare.py <reference folder> <folder> ...; largest difference in head"""
import sys
from pathlib import Path

import imod


def heads(folder):
    hds = next(Path(folder).rglob("GWF_1.hds"))
    return imod.mf6.open_hds(hds, hds.parent / "dis.dis.grb").compute()


ref = heads(sys.argv[1])
print(sys.argv[1], dict(ref.sizes), "min", float(ref.min()), "max", float(ref.max()), "nan", int(ref.isnull().sum()))
top = ref.isel(layer=0)
print("largest change in time in one cell", float((top.max("time") - top.min("time")).max()), "m")
for folder in sys.argv[2:]:
    h = heads(folder)
    print(folder, "nan", int(h.isnull().sum()), f"largest difference {float(abs(h - ref).max()):.3e} m")
