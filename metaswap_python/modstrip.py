"""Runs the test model modstrip with a MetaSWAP kernel. usage: modstrip.py <folder> <libmf6> <kernel> <database>"""
import shutil
import sys
import time
from pathlib import Path

root = Path(__file__).parents[1]
sys.path.insert(0, str(root))
import tomli_w  # noqa: E402

from imod_coupler.__main__ import run_coupler  # noqa: E402

out, mf6, kernel, database = [Path(a).resolve() for a in sys.argv[1:5]]
shutil.copytree(root / "tests/data/modstrip/input", out, dirs_exist_ok=True)
text = (out / "msw/para_sim_template.inp").read_text().replace("{{unsat_path}}", f"{database}\\")
(out / "msw/para_sim.inp").write_text(text)
coupling = {"mf6_model": "GWF_1", "mf6_msw_node_map": "./NODENR2SVAT.DXC", "mf6_msw_recharge_pkg": "rch_msw", "mf6_msw_recharge_map": "./RCHINDEX2SVAT.DXC"}
kernels = {"modflow6": {"dll": str(mf6), "work_dir": "."}, "metaswap": {"dll": str(kernel), "work_dir": "msw", "dll_dep_dir": str(kernel.parent)}}
toml = out / "imod_coupler.toml"
toml.write_text(tomli_w.dumps({"timing": True, "driver_type": "metamod", "driver": {"kernels": kernels, "coupling": [coupling]}}))
t = time.time()
run_coupler(toml)
print(f"\nmodstrip ready in {time.time() - t:.1f} s")
