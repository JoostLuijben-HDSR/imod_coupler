import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, FilePath, ValidationInfo, field_validator

from imod_coupler.drivers.kernel_config import Modflow6, Swap


class Kernels(BaseModel):
    modflow6: Modflow6
    swap: Swap


class Coupling(BaseModel):
    enable_sprinkling: bool  # true when sprinkling is active
    mf6_model: str  # the MODFLOW 6 model that will be coupled
    mf6_swap_recharge_pkg: str  # the recharge package that will be used for coupling
    mf6_swap_well_pkg: str | None = (
        None  # the well package that will be used for coupling when sprinkling is active
    )
    swap_mod2svat_file: FilePath  # the path to the node2svat file
    mf6_swap_node_map: FilePath  # the path to the node map file
    mf6_swap_recharge_map: FilePath  # the path to the recharge map file
    mf6_swap_sprinkling_map: FilePath | None = (
        None  # the path to the sprinkling map file
    )
    output_config_file: FilePath | None = None

    @field_validator("mf6_swap_node_map", "mf6_swap_recharge_map", "output_config_file")
    @classmethod
    def resolve_file_path(cls, file_path: FilePath) -> FilePath:
        return file_path.resolve()

    @field_validator("mf6_swap_well_pkg")
    @classmethod
    def validate_mf6_swap_well_pkg(
        cls, mf6_swap_well_pkg: str | None, info: ValidationInfo
    ) -> str | None:
        if info.data.get("enable_sprinkling") and mf6_swap_well_pkg is None:
            raise ValueError(
                "If `enable_sprinkling` is True, then `mf6_swap_well_pkg` needs to be set."
            )
        return mf6_swap_well_pkg

    @field_validator("mf6_swap_sprinkling_map")
    @classmethod
    def validate_mf6_swap_sprinkling_map(
        cls, mf6_swap_sprinkling_map: FilePath | None, info: ValidationInfo
    ) -> FilePath | None:
        if mf6_swap_sprinkling_map is not None:
            return mf6_swap_sprinkling_map.resolve()
        elif info.data.get("enable_sprinkling"):
            raise ValueError(
                "If `enable_sprinkling` is True, then `mf6_swap_sprinkling_map` needs to be set."
            )
        return mf6_swap_sprinkling_map


class SwapModConfig(BaseModel):
    kernels: Kernels
    coupling: list[Coupling]

    def __init__(self, config_dir: Path, **data: Any) -> None:
        """Model for the SwapMod config validated by pydantic

        The validation expects current working directory at config file level
        so it is changed during initialization

        Args:
            config_dir (Path): Directory where the config file resides
        """
        os.chdir(config_dir)
        super().__init__(**data)

    @field_validator("coupling")
    @classmethod
    def restrict_coupling_count(cls, coupling: list[Coupling]) -> list[Coupling]:
        if len(coupling) == 0:
            raise ValueError("At least one coupling has to be defined.")
        if len(coupling) > 1:
            raise ValueError("Multi-model coupling is not yet supported.")
        return coupling
