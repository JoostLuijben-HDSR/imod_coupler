"""SwapMod: the coupling between SWAP and MODFLOW 6

description:

"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from imod_coupler.config import BaseConfig
from imod_coupler.drivers.driver import Driver
from imod_coupler.drivers.swapmod.config import SwapModConfig
from imod_coupler.kernelwrappers.mf6_wrapper import Mf6Wrapper
from imod_coupler.kernelwrappers.swap_wrapper import SwapWrapper
from imod_coupler.logging.exchange_collector import ExchangeCollector
from imod_coupler.utils import MemoryExchange


class SwapMod(Driver):
    """The driver coupling SWAP and MODFLOW 6"""

    base_config: BaseConfig  # the parsed information from the configuration file
    swapmod_config: SwapModConfig  # the parsed information from the configuration file specific to SwapMod

    timing: bool  # true, when timing is enabled
    mf6: Mf6Wrapper  # the MODFLOW 6 XMI kernel
    swap: SwapWrapper  # the SWAP XMI kernel

    delt: float  # time step from MODFLOW 6 (leading)

    exchange_logger: ExchangeCollector  # writes the exchanged arrays, if configured
    couplings: dict[str, MemoryExchange]

    def __init__(self, base_config: BaseConfig, swapmod_config: SwapModConfig):
        """Constructs the `SwapMod` object"""
        self.base_config = base_config
        self.swapmod_config = swapmod_config
        self.coupling_config = swapmod_config.coupling[
            0
        ]  # Adapt as soon as we have multimodel support

    def initialize(self) -> None:
        self.mf6 = Mf6Wrapper(
            lib_path=self.swapmod_config.kernels.modflow6.dll,
            lib_dependency=self.swapmod_config.kernels.modflow6.dll_dep_dir,
            working_directory=self.swapmod_config.kernels.modflow6.work_dir,
            timing=self.base_config.timing,
        )
        self.swap = SwapWrapper(
            lib_path=self.swapmod_config.kernels.swap.dll,
            lib_dependency=self.swapmod_config.kernels.swap.dll_dep_dir,
            working_directory=self.swapmod_config.kernels.swap.work_dir,
            timing=self.base_config.timing,
        )
        # Print output to stdout
        self.mf6.set_int("ISTDOUTTOFILE", 0)
        self.mf6.initialize()
        self.mf6.set_head(self.coupling_config.mf6_model)
        self.swap.initialize()
        self.log_version()
        self.set_coupling()

    def get_exchange_logger(self) -> ExchangeCollector:
        if self.coupling_config.output_config_file is not None:
            exchange_logger = ExchangeCollector.from_file(
                self.coupling_config.output_config_file
            )
        else:
            exchange_logger = ExchangeCollector()
        return exchange_logger

    def get_coupled_nodes(
        self,
        swap_mod2svat_file: Path,
        mf6_swap_node_map: Path,
        mf6_swap_recharge_map: Path,
        mf6_swap_sprinkling_map: Path | None,
    ) -> dict[str, NDArray[np.int32]]:
        def svats2index(
            svat: NDArray[np.int32], svat_layer: NDArray[np.int32]
        ) -> NDArray[np.int32]:
            return np.array(
                [svat_lookup[svat[ii], svat_layer[ii]] for ii in range(len(svat))],
                dtype=np.int32,
            )

        # create a lookup, with the svat tuples (id, lay) as keys and the
        # swap internal indexes as values
        svat_lookup: dict[tuple[np.int32, np.int32], int] = {}
        svat_data: NDArray[np.int32] = np.loadtxt(
            swap_mod2svat_file, dtype=np.int32, ndmin=2
        )
        svat_id = svat_data[:, 1]
        svat_lay = svat_data[:, 2]
        for vi in range(svat_id.size):
            svat_lookup[(svat_id[vi], svat_lay[vi])] = vi

        coupling_tables: dict[str, NDArray[np.int32]] = {}
        gwf_table: NDArray[np.int32] = np.loadtxt(
            mf6_swap_node_map, dtype=np.int32, ndmin=2
        )
        coupling_tables["mf6_gwf_nodes"] = (
            gwf_table[:, 0] - 1
        )  # mf6 nodes are one based
        coupling_tables["swap_gwf_nodes"] = svats2index(
            gwf_table[:, 1], gwf_table[:, 2]
        )

        rch_table: NDArray[np.int32] = np.loadtxt(
            mf6_swap_recharge_map, dtype=np.int32, ndmin=2
        )
        coupling_tables["mf6_rch_nodes"] = rch_table[:, 0] - 1
        coupling_tables["swap_rch_nodes"] = svats2index(
            rch_table[:, 1], rch_table[:, 2]
        )
        if mf6_swap_sprinkling_map is not None:
            well_table: NDArray[np.int32] = np.loadtxt(
                mf6_swap_sprinkling_map, dtype=np.int32, ndmin=2
            )
            coupling_tables["mf6_well_nodes"] = well_table[:, 0] - 1
            coupling_tables["swap_well_nodes"] = svats2index(
                well_table[:, 1], well_table[:, 2]
            )
        return coupling_tables

    def set_coupling(self) -> None:
        mf6_model = self.coupling_config.mf6_model

        # conversion terms:
        # by using 1.0 as numerator we assume a summmation for 1:n couplings
        # MetaSWAP/SSS gives SC1*area, MODFLOW by default needs SS, convert here.
        # When MODFLOW is configured to use SC1 explicitly via the
        # STORAGECOEFFICIENT option in the STO package, no conversion is needed
        # i.,e., conversion_terms = 1
        # To do: what if we have a 1:n coupling?
        mf6_area = self.mf6.get_area(mf6_model)
        if self.mf6.has_sc1(mf6_model):
            conversion_terms_storage = np.ones_like(mf6_area)
        else:
            # TODO: SWAP provides sy, not sc1*area as MetaSWAP does: divide by the
            # thickness only. Unaffected when STORAGECOEFFICIENT is set.
            mf6_top = self.mf6.get_top(mf6_model)
            mf6_bot = self.mf6.get_bot(mf6_model)
            conversion_terms_storage = 1.0 / (mf6_area * (mf6_top - mf6_bot))

        # recharge: MODFLOW expects m/d, SWAP supplies cm3/cm2/d = cm/d
        mf6_recharge = self.mf6.get_recharge(
            mf6_model, self.coupling_config.mf6_swap_recharge_pkg
        )
        conversion_terms_recharge = np.full_like(mf6_recharge, 0.01)

        # get coupled indexes
        coupled_nodes = self.get_coupled_nodes(
            self.coupling_config.swap_mod2svat_file,
            self.coupling_config.mf6_swap_node_map,
            self.coupling_config.mf6_swap_recharge_map,
            self.coupling_config.mf6_swap_sprinkling_map
            if self.coupling_config.enable_sprinkling
            else None,
        )

        # get exchange logger
        self.exchange_logger = self.get_exchange_logger()
        # set couplings
        self.couplings = {
            "storage": MemoryExchange(
                self.swap.get_storage_ptr(),
                self.mf6.get_storage(mf6_model),
                coupled_nodes["swap_gwf_nodes"],
                coupled_nodes["mf6_gwf_nodes"],
                self.exchange_logger,
                "storage",
                ptr_b_conversion=conversion_terms_storage,
            ),
            "recharge": MemoryExchange(
                self.swap.get_volume_ptr(),
                mf6_recharge,
                coupled_nodes["swap_rch_nodes"],
                coupled_nodes["mf6_rch_nodes"],
                self.exchange_logger,
                "recharge",
                ptr_b_conversion=conversion_terms_recharge,
            ),
            "head": MemoryExchange(
                self.mf6.head[mf6_model],
                self.swap.get_head_ptr(),
                coupled_nodes["mf6_gwf_nodes"],
                coupled_nodes["swap_gwf_nodes"],
                self.exchange_logger,
                "head",
                exchange_operator="avg",
            ),
        }
        # TODO: the sprinkling mapping is built but never exchanged
        if self.coupling_config.enable_sprinkling:
            assert isinstance(self.coupling_config.mf6_swap_well_pkg, str)
            assert isinstance(self.coupling_config.mf6_swap_sprinkling_map, Path)
            # in this case we have a sprinkling demand from (Meta)SWAP
            mf6_sprinkling_tag = self.mf6.get_var_address(
                "BOUND", mf6_model, self.coupling_config.mf6_swap_well_pkg
            )
            self.couplings["sprinkling"] = MemoryExchange(
                self.swap.get_volume_ptr(),
                self.mf6.get_value_ptr(mf6_sprinkling_tag)[:, 0],
                coupled_nodes["swap_well_nodes"],
                coupled_nodes["mf6_well_nodes"],
                self.exchange_logger,
                "sprinkling",
                exchange_operator="sum",
            )

    def log_version(self) -> None:
        logger.info(f"MODFLOW version: {self.mf6.get_version()}")
        logger.info(f"SWAP version: {self.swap.get_version()}")

    def update(self) -> None:
        # heads to SWAP
        self.exchange_mod2swap()

        # we cannot set the timestep (yet) in Modflow
        # -> set to the (dummy) value 0.0 for now
        self.mf6.prepare_time_step(0.0)
        self.delt = self.mf6.get_time_step()
        self.swap.prepare_time_step(self.delt)
        self.swap.do_time_step()
        self.exchange_swap2mod()

        # convergence loop
        self.mf6.prepare_solve(1)
        for kiter in range(1, self.mf6.max_iter + 1):
            has_converged = self.do_iter(1)
            if has_converged:
                logger.debug(f"MF6-SWAP converged in {kiter} iterations")
                break
        # TODO: non-convergence passes silently; raise or warn, as in MetaMod
        self.mf6.finalize_solve(1)

        self.mf6.finalize_time_step()
        self.swap.finalize_time_step()
        self.log_exchanges()

    def log_exchanges(self) -> None:
        for coupling in self.couplings.values():
            coupling.log(
                self.get_current_time(),
            )

    def finalize(self) -> None:
        self.mf6.finalize()
        self.swap.finalize()
        # not MetaMod's coupling.finalize_log(): it looks up the exchange by its label,
        # whereas MemoryExchange.log() writes to label + "_a" and label + "_b"
        self.exchange_logger.finalize()

    def get_current_time(self) -> float:
        return self.mf6.get_current_time()

    def get_end_time(self) -> float:
        return self.mf6.get_end_time()

    def exchange_swap2mod(self) -> None:
        """Exchange SWAP to MODFLOW 6: storage and recharge"""
        self.couplings["storage"].exchange()
        self.couplings["recharge"].exchange()

    def exchange_mod2swap(self) -> None:
        """Exchange MODFLOW 6 to SWAP: heads"""
        self.couplings["head"].exchange()

    def do_iter(self, sol_id: int) -> bool:
        """Execute a single iteration"""
        has_converged = self.mf6.solve(sol_id)
        self.exchange_mod2swap()
        self.swap.do_time_step()
        self.exchange_swap2mod()
        return has_converged

    def report_timing_totals(self) -> None:
        total_mf6 = self.mf6.report_timing_totals()
        total_swap = self.swap.report_timing_totals()
        total = total_mf6 + total_swap
        logger.info(
            f"Total elapsed time in kernel MODFLOW6  : {total_mf6:0.6f} seconds"
        )
        logger.info(
            f"Total elapsed time in kernel SWAP      : {total_swap:0.6f} seconds"
        )
        logger.info(f"Total elapsed time in numerical kernels: {total:0.6f} seconds")
