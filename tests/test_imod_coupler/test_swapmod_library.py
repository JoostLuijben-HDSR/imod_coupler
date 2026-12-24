"""Run SwapMod with the real MODFLOW 6 library and a compiled stand-in for SWAP.

The stand-in behaves as a general head boundary, so MODFLOW 6 on its own, with a
GHB package instead of SWAP, has to give the same heads.
"""

import shutil
import subprocess
from pathlib import Path

import imod
import numpy as np
import pytest
import tomli_w
import xarray as xr
from xmipy import XmiWrapper

H0 = -1.0  # m
C = 1.0e-3  # 1/d


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_swapmod_library(
    coupled_mf6_model_storage_coefficient,
    tmp_path: Path,
    modflow_dll_devel: Path,
    run_coupler_function,
):
    simulation = coupled_mf6_model_storage_coefficient
    gwf = simulation["GWF_1"]
    coupled = gwf["rch_msw"].dataset["rate"].squeeze(drop=True).notnull()
    sto = gwf["sto"].dataset["storage_coefficient"].sel(layer=1)
    area = 100.0 * abs(float(gwf["dis"].dataset["dx"])) / 100.0
    area *= abs(float(gwf["dis"].dataset["dy"]))

    # coupled run
    dev = tmp_path / "dev"
    simulation.write(dev / "modflow6")
    (dev / "swap").mkdir()
    nodes = np.flatnonzero(coupled.values.ravel()) + 1
    svat = np.arange(nodes.size) + 1
    lay = np.ones_like(svat)
    np.savetxt(dev / "node.dxc", np.column_stack([nodes, svat, lay]), fmt="%d")
    np.savetxt(dev / "rch.dxc", np.column_stack([svat, svat, lay]), fmt="%d")
    (dev / "swap" / "swap_stub.txt").write_text(f"{svat.size} {float(sto)} {C} {H0}\n")
    source = Path(__file__).parents[1] / "swap_stub" / "swap_stub.c"
    lib = dev / "swap" / "libswap_stub.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-o", lib, source], check=True)
    config = {
        "timing": False,
        "log_level": "INFO",
        "driver_type": "swapmod",
        "driver": {
            "kernels": {
                "modflow6": {"dll": str(modflow_dll_devel), "work_dir": "modflow6"},
                "swap": {"dll": str(lib), "work_dir": "swap"},
            },
            "coupling": [
                {
                    "enable_sprinkling": False,
                    "mf6_model": "GWF_1",
                    "mf6_swap_recharge_pkg": "rch_msw",
                    "swap_mod2svat_file": "node.dxc",
                    "mf6_swap_node_map": "node.dxc",
                    "mf6_swap_recharge_map": "rch.dxc",
                }
            ],
        },
    }
    with open(dev / "imod_coupler.toml", "wb") as f:
        tomli_w.dump(config, f)
    run_coupler_function(dev / "imod_coupler.toml")

    # MODFLOW 6 on its own, GHB instead of SWAP
    ref = tmp_path / "ref"
    head = xr.full_like(coupled, H0, dtype=float).where(coupled)
    head = head.assign_coords(layer=1)
    gwf["ghb"] = imod.mf6.GeneralHeadBoundary(
        head=head, conductance=(head * 0.0 + C * area), save_flows=True
    )
    simulation.write(ref / "modflow6")
    mf6 = XmiWrapper(modflow_dll_devel, working_directory=ref / "modflow6")
    mf6.initialize()
    while mf6.get_current_time() < mf6.get_end_time():
        mf6.update()
    mf6.finalize()

    def heads(path):
        path = path / "modflow6" / "GWF_1"
        return imod.mf6.open_hds(path / "GWF_1.hds", path / "dis.dis.grb").compute()

    dev_head, ref_head = heads(dev), heads(ref)
    for name, h in (("coupled", dev_head), ("reference", ref_head)):
        v = h.values
        print(name, v.shape, np.nanmin(v), np.nanmax(v), int(np.isnan(v).sum()))
        print(v[[0, 1, 2, -1], 0, 0, :], h.time.values[[0, 1, -1]])
    difference = float(abs(dev_head - ref_head).max())
    change = float(abs(ref_head - ref_head.isel(time=0)).max())
    print(
        f"cells {svat.size}, days {dev_head.time.size}, "
        f"head change {change:.4f} m, max difference {difference:.6f} m"
    )
    assert change > 0.05
    assert difference < 0.001
