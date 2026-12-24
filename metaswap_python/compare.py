"""usage: compare.py <reference folder> <folder> ...; differences in head (cm)"""
import sys
from pathlib import Path

import numpy as np


def heads(folder):
    files = [f for f in Path(folder).rglob("*") if f.suffix.lower() in (".hds", ".hed")]
    raw = np.fromfile(files[0], np.uint8)
    ncol, nrow = raw[40:48].view("<i4")                                # header of 52 bytes before the heads of each layer
    h = raw.reshape(-1, 52 + 8 * ncol * nrow)[:, 52:].copy().view("<f8")
    h[abs(h) > 1e20] = np.nan
    return h


ref = heads(sys.argv[1])
print(sys.argv[1], ref.shape, f"heads {np.nanmin(ref):.2f} to {np.nanmax(ref):.2f} m")
for folder in sys.argv[2:]:
    h = heads(folder)
    d = abs(h - ref)[~np.isnan(ref)] * 100
    print(f"{folder}: nan {int((np.isnan(h) != np.isnan(ref)).sum())}, median {np.median(d):.4f}, 99% {np.percentile(d, 99):.3f}, max {d.max():.3f} cm")
