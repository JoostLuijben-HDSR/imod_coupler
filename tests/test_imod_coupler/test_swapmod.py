"""Tests of the SwapMod driver with fake kernels, so without the SWAP and MODFLOW 6
libraries."""

from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import pytest
from numpy.typing import NDArray

from imod_coupler.config import BaseConfig
from imod_coupler.drivers.driver import get_driver
from imod_coupler.drivers.swapmod.config import SwapModConfig
from imod_coupler.drivers.swapmod.swapmod import SwapMod
from imod_coupler.logging.exchange_collector import ExchangeCollector

MF6_MODEL = "gwf"


class FakeMf6:
    """Three cells with storage coefficient; recharge on the three cells"""

    def __init__(self, calls: list[str], n_converge: int = 2):
        self.calls = calls
        self.n_converge = n_converge
        self.n_solve = 0
        self.head = {MF6_MODEL: np.array([1.0, 2.0, 3.0])}
        self.storage = np.array([-1.0, -1.0, -1.0])
        self.recharge = np.array([-1.0, -1.0, -1.0])
        self.max_iter = 10

    def set_head(self, model: str) -> None:
        pass

    def has_sc1(self, model: str) -> bool:
        return True

    def get_area(self, model: str) -> NDArray[np.float64]:
        return np.array([100.0, 100.0, 100.0])

    def get_top(self, model: str) -> NDArray[np.float64]:
        return np.array([0.0, 0.0, 0.0])

    def get_bot(self, model: str) -> NDArray[np.float64]:
        return np.array([-2.0, -4.0, -5.0])

    def get_storage(self, model: str) -> NDArray[np.float64]:
        return self.storage

    def get_recharge(self, model: str, package: str) -> NDArray[np.float64]:
        return self.recharge

    def prepare_time_step(self, dt: float) -> None:
        self.calls.append("mf6.prepare_time_step")

    def get_time_step(self) -> float:
        return 1.0

    def prepare_solve(self, sol_id: int) -> None:
        self.calls.append("mf6.prepare_solve")

    def solve(self, sol_id: int) -> bool:
        self.calls.append("mf6.solve")
        self.n_solve += 1
        return self.n_solve >= self.n_converge

    def finalize_solve(self, sol_id: int) -> None:
        self.calls.append("mf6.finalize_solve")

    def finalize_time_step(self) -> None:
        self.calls.append("mf6.finalize_time_step")

    def get_current_time(self) -> float:
        return 1.0


class FakeSwap:
    """Two SWAP columns, coupled to cells 1 and 3"""

    def __init__(self, calls: list[str]):
        self.calls = calls
        self.head = np.array([0.0, 0.0])
        self.recharge = np.array([0.5, -0.2])  # cm/d
        self.storage = np.array([0.1, 0.3])  # specific yield

    def get_head_ptr(self) -> NDArray[np.float64]:
        return self.head

    def get_volume_ptr(self) -> NDArray[np.float64]:
        return self.recharge

    def get_storage_ptr(self) -> NDArray[np.float64]:
        return self.storage

    def prepare_time_step(self, dt: float) -> None:
        self.calls.append("swap.prepare_time_step")

    def do_time_step(self) -> None:
        self.calls.append("swap.do_time_step")

    def finalize_time_step(self) -> None:
        self.calls.append("swap.finalize_time_step")


def write_config(tmp_path: Path) -> dict[str, Any]:
    """Writes the files a SwapMod config points to; returns the driver section"""
    for name in ("libmf6.dll", "swap.dll"):
        (tmp_path / name).touch()
    for name in ("mf6", "swap"):
        (tmp_path / name).mkdir(exist_ok=True)
    # columns: mf6 node (1-based), svat, layer
    np.savetxt(tmp_path / "node2svat.dxc", [[1, 1, 1], [3, 2, 1]], fmt="%d")
    np.savetxt(tmp_path / "rch2svat.dxc", [[1, 1, 1], [3, 2, 1]], fmt="%d")
    return {
        "kernels": {
            "modflow6": {"dll": "libmf6.dll", "dll_dep_dir": "mf6", "work_dir": "mf6"},
            "swap": {"dll": "swap.dll", "dll_dep_dir": "swap", "work_dir": "swap"},
        },
        "coupling": [
            {
                "enable_sprinkling": False,
                "mf6_model": MF6_MODEL,
                "mf6_swap_recharge_pkg": "rch",
                "swap_mod2svat_file": "node2svat.dxc",
                "mf6_swap_node_map": "node2svat.dxc",
                "mf6_swap_recharge_map": "rch2svat.dxc",
            }
        ],
    }


def coupled_driver(
    tmp_path: Path, n_converge: int = 2
) -> tuple[SwapMod, FakeMf6, FakeSwap, list[str]]:
    config = SwapModConfig(config_dir=tmp_path, **write_config(tmp_path))
    base_config = BaseConfig(driver_type="swapmod", driver=config)
    driver = SwapMod(base_config, config)
    calls: list[str] = []
    mf6 = FakeMf6(calls, n_converge=n_converge)
    swap = FakeSwap(calls)
    driver.mf6 = mf6  # type: ignore[assignment]
    driver.swap = swap  # type: ignore[assignment]
    driver.exchange_logger = ExchangeCollector()
    driver.couple()
    return driver, mf6, swap, calls


def test_config(tmp_path: Path) -> None:
    config = SwapModConfig(config_dir=tmp_path, **write_config(tmp_path))
    assert (
        config.coupling[0].mf6_swap_node_map == (tmp_path / "node2svat.dxc").resolve()
    )


def test_config_missing_map(tmp_path: Path) -> None:
    driver_config = write_config(tmp_path)
    driver_config["coupling"][0]["mf6_swap_recharge_map"] = "missing.dxc"
    with pytest.raises(pydantic.ValidationError):
        SwapModConfig(config_dir=tmp_path, **driver_config)


def test_get_driver(tmp_path: Path) -> None:
    config_dict = {"driver_type": "swapmod", "driver": write_config(tmp_path)}
    base_config = BaseConfig(**config_dict)
    driver = get_driver(config_dict, tmp_path, base_config)
    assert isinstance(driver, SwapMod)


def test_exchange_mod2swap(tmp_path: Path) -> None:
    driver, _, swap, _ = coupled_driver(tmp_path)
    driver.exchange_mod2swap()
    # heads of cells 1 and 3, unchanged units
    np.testing.assert_array_equal(swap.head, [1.0, 3.0])


def test_exchange_swap2mod(tmp_path: Path) -> None:
    driver, mf6, _, _ = coupled_driver(tmp_path)
    driver.exchange_swap2mod()
    # specific yield is the storage coefficient; cell 2 is not coupled
    np.testing.assert_allclose(mf6.storage, [0.1, -1.0, 0.3])
    # cm/d -> m/d
    np.testing.assert_allclose(mf6.recharge, [0.005, -1.0, -0.002])


def test_update_order(tmp_path: Path) -> None:
    driver, _, _, calls = coupled_driver(tmp_path, n_converge=2)
    driver.update()
    iteration = ["mf6.solve", "swap.do_time_step"]
    assert calls == [
        "mf6.prepare_time_step",
        "swap.prepare_time_step",
        "swap.do_time_step",
        "mf6.prepare_solve",
        *iteration,
        *iteration,
        "mf6.finalize_solve",
        "mf6.finalize_time_step",
        "swap.finalize_time_step",
    ]


def test_update_heads_reach_swap_every_iteration(tmp_path: Path) -> None:
    driver, mf6, swap, _ = coupled_driver(tmp_path, n_converge=3)
    seen = []

    def do_time_step() -> None:
        seen.append(swap.head.copy())

    solve = mf6.solve

    def solve_and_change_head(sol_id: int) -> bool:
        mf6.head[MF6_MODEL] += 1.0
        return solve(sol_id)

    swap.do_time_step = do_time_step  # type: ignore[method-assign]
    mf6.solve = solve_and_change_head  # type: ignore[method-assign]
    driver.update()
    # first with the initial heads, then with the heads of each iteration
    np.testing.assert_array_equal(
        seen, [[1.0, 3.0], [2.0, 4.0], [3.0, 5.0], [4.0, 6.0]]
    )
