"""usage: compare_tests.py <folder with the dll> <folder with the Python version>; heads and exchanges with Ribasim of all tests in both folders"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def models(folder):
    """pytest shortens the names, so models are recognised by their name and their input files"""
    found = {}
    for d in Path(folder).rglob("develop"):
        if d.is_dir():
            files = [f for p in ("metaswap/scap_svat.inp", "metaswap/area_svat.inp", "metaswap/mod2svat.inp", "modflow6/*/sto.sto") for f in sorted(d.glob(p))]
            found[d.parent.name + " " + hashlib.md5(b"".join(f.read_bytes() for f in files)).hexdigest()[:4]] = d
    return found


def heads(file):
    raw = np.fromfile(file, np.uint8)
    if not len(raw):
        return np.zeros(0)
    ncol, nrow = raw[40:48].view("<i4")
    h = raw.reshape(-1, 52 + 8 * ncol * nrow)[:, 52:].copy().view("<f8")
    h[abs(h) > 1e20] = np.nan
    return h


a, b = models(sys.argv[1]), models(sys.argv[2])
for name in sorted(a):
    if name not in b:
        continue
    for f in sorted(a[name].rglob("*.hds")):
        g = b[name] / f.relative_to(a[name])
        x = heads(f)
        y = heads(g) if g.exists() else np.zeros(0)
        if x.shape != y.shape or not len(x):
            print(f"{name}: no complete heads, {x.shape} {y.shape}")
            continue
        d = abs(x - y)[~np.isnan(x)] * 100
        print(f"{name}: heads differ median {np.median(d):.4f}, 99% {np.percentile(d, 99):.3f}, max {d.max():.3f} cm")
    for f in sorted(a[name].rglob("results/basin.nc")):
        g = b[name] / f.relative_to(a[name])
        if g.exists():
            p, q = xr.open_dataset(f).to_dataframe(), xr.open_dataset(g).to_dataframe()
            for k in ("level", "drainage", "infiltration"):
                scale = 86400 / len(p.index.get_level_values(0).unique()) if k != "level" else 1
                u, v = p[k].groupby("node_id").sum() * scale, q[k].groupby("node_id").sum() * scale
                if k == "level":
                    print(f"   Ribasim level: max difference {abs(p[k].to_numpy() - q[k].to_numpy()).max() * 100:.3f} cm")
                else:
                    print(f"   Ribasim {k} per basin (m3/d): dll {np.round(u.to_numpy()[:6], 3)}, Python {np.round(v.to_numpy()[:6], 3)}")
