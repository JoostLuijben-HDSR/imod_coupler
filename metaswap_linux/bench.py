"""Larger version of the test model of iMOD Coupler, to compare time and heads.
usage: bench.py <n> <folder> <libmf6> <libMetaSWAP> <database> [command to start imodc]"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tomli
import tomli_w
import xarray as xr

root = Path(__file__).parents[1]
sys.path[:0] = [str(root), str(root / "tests")]
from fixtures import common  # noqa: E402

n = int(sys.argv[1])
out = Path(sys.argv[2]).resolve()
mf6lib, mswlib, database = [Path(a).resolve() for a in sys.argv[3:6]]
start = sys.argv[6:] or [sys.executable, "-m", "imod_coupler"]

x = [100.0 * (i + 1) for i in range(5 * n)]
y = [100.0 * (3 * n - i) for i in range(3 * n)]
dz = np.array([0.2, 10.0, 100.0])
times = pd.date_range("1/1/1971", periods=int(os.environ.get("BENCH_DAYS", 60)), freq="D")
common.grid_sizes = lambda: (x, y, np.arange(3) + 1, 100.0, -100.0, dz)
common.get_times = lambda: times
from fixtures import fixture_metaswap, fixture_modflow  # noqa: E402
from imod import mf6  # noqa: E402
from primod import MetaMod, MetaModDriverCoupling  # noqa: E402

idomain = fixture_modflow.make_idomain()
sim = fixture_modflow.make_coupled_mf6_model(idomain)
sim["GWF_1"] = fixture_modflow.convert_storage_package(sim["GWF_1"])

rows = np.array([[0.5, np.nan, 1.0], [0.5, 1.0, np.nan]])
rows = np.tile(rows, (1, n))[:, :, None] * np.ones(5 * n)
coords = {"y": y, "x": x, "dx": 100.0, "dy": -100.0}
area = xr.DataArray(rows, {"subunit": [0, 1], **coords}, ("subunit", "y", "x")) * 1e4
active = xr.DataArray(np.ones((3 * n, 5 * n), bool), {"y": y, "x": x}, ("y", "x"))
active[:, 0] = False
bottom = -xr.DataArray(np.cumsum(dz), {"layer": idomain.layer}, ("layer",))
dis = mf6.StructuredDiscretization(idomain=idomain, top=0.0, bottom=bottom)
msw = fixture_metaswap.metaswap_model(times, area, active, dis, "./unsat_database", "groundwater")
msw.simulation_settings["unsa_svat_path"] = database
msw.pop("sprinkling")

# showers and dry days, more rain in the east, so that the groundwater level really moves
rain = np.random.RandomState(1).gamma(0.3, 25.0, len(times))
meteo = msw["meteo_grid"].dataset
east = xr.DataArray(np.linspace(0.5, 1.5, len(x)), {"x": x}, ("x",))
meteo["precipitation"] = (meteo["precipitation"] * xr.DataArray(rain, {"time": times}, ("time",)) * east).transpose("time", "y", "x")
meteo["evapotranspiration"] = meteo["evapotranspiration"] * 0.2

coupling = MetaModDriverCoupling(mf6_model="GWF_1", mf6_recharge_package="rch_msw")
MetaMod(msw, sim, coupling_list=[coupling]).write(
    out, modflow6_dll=mf6lib, metaswap_dll=mswlib, metaswap_dll_dependency=mswlib.parent
)
toml = out / "imod_coupler.toml"
config = tomli.loads(toml.read_text())
config["timing"] = True
toml.write_text(tomli_w.dumps(config))
t = time.time()
log = subprocess.run([*start, str(toml)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
text = log.stdout.decode(errors="replace")
print("\n".join(r for r in text.splitlines() if "Let op" in r or "Total elapsed" in r or "terminated" in r or "rror" in r))
print(f"cells {idomain.size}, days {len(times)}, wall time {time.time() - t:.1f} s, exit code {log.returncode}")
sys.exit(log.returncode)
