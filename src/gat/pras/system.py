"""PRAS ``SystemModel``: in-memory representation and ``.pras`` HDF5 I/O.

Array convention inside this module is *entity-major*: shape
``(n_entities, n_timesteps)``. On disk the PRAS spec stores *timestep-major*
C-order matrices ``(n_timesteps, n_entities)`` — the same bytes Julia sees
as ``(n_entities, n_timesteps)`` column-major.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

ArrayLike = Union[float, int, Sequence[float], np.ndarray]

_TIME_UNIT_HOURS = {"sec": 1.0 / 3600.0, "min": 1.0 / 60.0, "h": 1.0, "d": 24.0}
_REQUIRED_ATTRS = (
    "pras_dataversion",
    "start_timestamp",
    "timestep_count",
    "timestep_length",
    "timestep_unit",
    "power_unit",
    "energy_unit",
)
# Written files stay on the 0.7 layout (no initialsoc / demandresponses)
# so they round-trip through PRASFiles.jl 0.5–0.7 as well as this reader.
_WRITE_VERSION = "v0.7.0"
_STRING_LENGTH = 64


def _as_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("ascii", errors="replace").rstrip("\x00")
    if isinstance(value, np.bytes_):
        return value.tobytes().decode("ascii", errors="replace").rstrip("\x00")
    return str(value)


def _broadcast(value: ArrayLike, shape: tuple[int, int], dtype) -> np.ndarray:
    """Broadcast a scalar, 1-d, or 2-d value to ``shape`` (entities, time)."""
    arr = np.asarray(value)
    n_ent, n_t = shape
    if arr.ndim == 0 or arr.size == 1:
        return np.full(shape, arr.reshape(()), dtype=dtype)
    if arr.shape == shape:
        return np.asarray(arr, dtype=dtype)
    if arr.ndim == 1 and arr.size == n_ent:
        return np.repeat(arr.reshape(n_ent, 1), n_t, axis=1).astype(dtype)
    if arr.ndim == 1 and arr.size == n_t:
        return np.repeat(arr.reshape(1, n_t), n_ent, axis=0).astype(dtype)
    # HDF5 on-disk orientation (time, entities)
    if arr.shape == (n_t, n_ent):
        return np.asarray(arr.T, dtype=dtype)
    raise ValueError(
        f"cannot broadcast array of shape {arr.shape} to {shape} "
        f"(entities, timesteps)"
    )


def _entity_time(arr: np.ndarray, n_timesteps: int, n_entities: int) -> np.ndarray:
    """Normalize an HDF5 matrix to ``(n_entities, n_timesteps)``."""
    arr = np.asarray(arr)
    if arr.ndim == 1:
        if arr.size == n_entities:
            return np.repeat(arr.reshape(n_entities, 1), n_timesteps, axis=1)
        if arr.size == n_timesteps:
            return np.repeat(arr.reshape(1, n_timesteps), n_entities, axis=0)
    if arr.shape == (n_timesteps, n_entities):
        return arr.T
    if arr.shape == (n_entities, n_timesteps):
        return arr
    raise ValueError(
        f"unexpected matrix shape {arr.shape}; expected "
        f"({n_timesteps}, {n_entities}) timestep-major or "
        f"({n_entities}, {n_timesteps}) entity-major"
    )


def _decode_core(dataset) -> list[dict[str, str]]:
    rows = []
    data = dataset[()]
    names = dataset.dtype.names or ()
    for rec in np.atleast_1d(data):
        row = {}
        for name in names:
            row[name] = _as_str(rec[name])
        rows.append(row)
    return rows


def _string_dtype(fields: Sequence[str], length: int = _STRING_LENGTH):
    return np.dtype([(name, f"S{length}") for name in fields])


def _encode_core(rows: Sequence[dict[str, str]], fields: Sequence[str], length: int):
    dtype = _string_dtype(fields, length)
    recs = np.zeros(len(rows), dtype=dtype)
    for i, row in enumerate(rows):
        for name in fields:
            recs[i][name] = row[name].encode("ascii")[:length]
    return recs


@dataclass
class Region:
    name: str
    load: ArrayLike


@dataclass
class Generator:
    name: str
    region: str
    capacity: ArrayLike
    category: str = "-"
    failure: ArrayLike = 0.0
    repair: ArrayLike = 1.0


@dataclass
class Storage:
    name: str
    region: str
    charge_capacity: ArrayLike
    discharge_capacity: ArrayLike
    energy_capacity: ArrayLike
    category: str = "storage"
    charge_efficiency: ArrayLike = 1.0
    discharge_efficiency: ArrayLike = 1.0
    carryover_efficiency: ArrayLike = 1.0
    failure: ArrayLike = 0.0
    repair: ArrayLike = 1.0
    initial_soc: float = 0.0


@dataclass
class Line:
    name: str
    region_from: str
    region_to: str
    forward_capacity: ArrayLike
    backward_capacity: ArrayLike
    category: str = "-"
    failure: ArrayLike = 0.0
    repair: ArrayLike = 1.0


@dataclass
class Interface:
    region_from: str
    region_to: str
    forward_capacity: ArrayLike
    backward_capacity: Optional[ArrayLike] = None


@dataclass
class SystemModel:
    """In-memory PRAS system.

    Timeseries arrays are entity-major ``(n_entities, n_timesteps)``.
    Construct from components (tests) or :meth:`from_pras` (``.pras`` file).
    """

    n_timesteps: int
    region_names: list[str]
    load: np.ndarray
    gen_names: list[str] = field(default_factory=list)
    gen_categories: list[str] = field(default_factory=list)
    gen_region: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    gen_capacity: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    gen_failure: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    gen_repair: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    stor_names: list[str] = field(default_factory=list)
    stor_categories: list[str] = field(default_factory=list)
    stor_region: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    stor_charge_capacity: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    stor_discharge_capacity: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0))
    )
    stor_energy_capacity: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    stor_charge_efficiency: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    stor_discharge_efficiency: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0))
    )
    stor_carryover_efficiency: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0))
    )
    stor_failure: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    stor_repair: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    stor_initial_soc: np.ndarray = field(default_factory=lambda: np.zeros(0))
    interface_from: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    interface_to: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    interface_forward: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    interface_backward: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    line_names: list[str] = field(default_factory=list)
    line_categories: list[str] = field(default_factory=list)
    line_from: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    line_to: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    line_forward: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    line_backward: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    line_failure: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    line_repair: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    line_interface: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    timestep_length: int = 1
    timestep_unit: str = "h"
    power_unit: str = "MW"
    energy_unit: str = "MWh"
    start_timestamp: str = "2015-01-01T00:00:00+00:00"
    pras_dataversion: str = _WRITE_VERSION
    attrs: dict[str, str] = field(default_factory=dict)
    name: str = ""

    def __post_init__(self) -> None:
        self.region_names = list(self.region_names)
        self.load = np.asarray(self.load, dtype=float)
        if self.load.ndim == 1:
            self.load = self.load.reshape(len(self.region_names), -1)
        if self.n_timesteps != self.load.shape[1]:
            # allow load to define horizon when constructed via :meth:`build`
            if self.load.shape[1] and self.n_timesteps <= 0:
                self.n_timesteps = int(self.load.shape[1])
        self.gen_region = np.asarray(self.gen_region, dtype=int)
        self.stor_region = np.asarray(self.stor_region, dtype=int)
        self.interface_from = np.asarray(self.interface_from, dtype=int)
        self.interface_to = np.asarray(self.interface_to, dtype=int)
        self.line_from = np.asarray(self.line_from, dtype=int)
        self.line_to = np.asarray(self.line_to, dtype=int)
        self.line_interface = np.asarray(self.line_interface, dtype=int)
        if self.stor_initial_soc is None or len(np.asarray(self.stor_initial_soc)) == 0:
            self.stor_initial_soc = np.zeros(len(self.stor_names), dtype=float)
        else:
            self.stor_initial_soc = np.asarray(self.stor_initial_soc, dtype=float)

    # ------------------------------------------------------------------
    # derived
    # ------------------------------------------------------------------

    @property
    def n_regions(self) -> int:
        return len(self.region_names)

    @property
    def n_generators(self) -> int:
        return len(self.gen_names)

    @property
    def n_storages(self) -> int:
        return len(self.stor_names)

    @property
    def n_interfaces(self) -> int:
        return int(self.interface_from.size)

    @property
    def n_lines(self) -> int:
        return len(self.line_names)

    @property
    def timestep_hours(self) -> float:
        try:
            return float(self.timestep_length) * _TIME_UNIT_HOURS[self.timestep_unit]
        except KeyError as exc:
            raise ValueError(
                f"unrecognized timestep_unit {self.timestep_unit!r}; "
                "expected one of sec, min, h, d"
            ) from exc

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        start = pd.Timestamp(self.start_timestamp)
        freq = pd.Timedelta(hours=self.timestep_hours)
        return pd.date_range(start=start, periods=self.n_timesteps, freq=freq)

    def region_index(self, name: str) -> int:
        try:
            return self.region_names.index(name)
        except ValueError as exc:
            raise KeyError(f"unknown region {name!r}") from exc

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        regions: Sequence[Region],
        generators: Sequence[Generator] = (),
        storages: Sequence[Storage] = (),
        interfaces: Sequence[Interface] = (),
        lines: Sequence[Line] = (),
        n_timesteps: Optional[int] = None,
        timestep_length: int = 1,
        timestep_unit: str = "h",
        start_timestamp: str = "2015-01-01T00:00:00+00:00",
        name: str = "",
    ) -> "SystemModel":
        """Build a system from component dataclasses, broadcasting scalars."""
        region_names = [r.name for r in regions]
        if len(set(region_names)) != len(region_names):
            raise ValueError("region names must be unique")
        if n_timesteps is None:
            # infer from the first non-scalar load
            n_timesteps = _infer_horizon([r.load for r in regions])
        n_t = int(n_timesteps)
        n_r = len(region_names)
        load = np.vstack([_broadcast(r.load, (1, n_t), float) for r in regions])

        gen_names, gen_cats, gen_region = [], [], []
        gen_cap, gen_fail, gen_repair = [], [], []
        for g in generators:
            gen_names.append(g.name)
            gen_cats.append(g.category)
            gen_region.append(region_names.index(g.region))
            gen_cap.append(_broadcast(g.capacity, (1, n_t), float)[0])
            gen_fail.append(_broadcast(g.failure, (1, n_t), float)[0])
            gen_repair.append(_broadcast(g.repair, (1, n_t), float)[0])

        stor_names, stor_cats, stor_region = [], [], []
        s_ch, s_dis, s_en = [], [], []
        s_che, s_dise, s_coe = [], [], []
        s_fail, s_repair, s_soc = [], [], []
        for s in storages:
            stor_names.append(s.name)
            stor_cats.append(s.category)
            stor_region.append(region_names.index(s.region))
            s_ch.append(_broadcast(s.charge_capacity, (1, n_t), float)[0])
            s_dis.append(_broadcast(s.discharge_capacity, (1, n_t), float)[0])
            s_en.append(_broadcast(s.energy_capacity, (1, n_t), float)[0])
            s_che.append(_broadcast(s.charge_efficiency, (1, n_t), float)[0])
            s_dise.append(_broadcast(s.discharge_efficiency, (1, n_t), float)[0])
            s_coe.append(_broadcast(s.carryover_efficiency, (1, n_t), float)[0])
            s_fail.append(_broadcast(s.failure, (1, n_t), float)[0])
            s_repair.append(_broadcast(s.repair, (1, n_t), float)[0])
            s_soc.append(float(s.initial_soc))

        if_from, if_to, if_fwd, if_bwd = [], [], [], []
        for iface in interfaces:
            if_from.append(region_names.index(iface.region_from))
            if_to.append(region_names.index(iface.region_to))
            if_fwd.append(_broadcast(iface.forward_capacity, (1, n_t), float)[0])
            bwd = (
                iface.backward_capacity
                if iface.backward_capacity is not None
                else iface.forward_capacity
            )
            if_bwd.append(_broadcast(bwd, (1, n_t), float)[0])

        line_names, line_cats = [], []
        line_from, line_to = [], []
        line_fwd, line_bwd, line_fail, line_repair = [], [], [], []
        line_iface = []
        iface_lookup = {(f, t): i for i, (f, t) in enumerate(zip(if_from, if_to))}
        # reverse lookup too
        for (f, t), i in list(iface_lookup.items()):
            iface_lookup.setdefault((t, f), i)

        for line in lines:
            line_names.append(line.name)
            line_cats.append(line.category)
            f = region_names.index(line.region_from)
            t = region_names.index(line.region_to)
            line_from.append(f)
            line_to.append(t)
            line_fwd.append(_broadcast(line.forward_capacity, (1, n_t), float)[0])
            line_bwd.append(_broadcast(line.backward_capacity, (1, n_t), float)[0])
            line_fail.append(_broadcast(line.failure, (1, n_t), float)[0])
            line_repair.append(_broadcast(line.repair, (1, n_t), float)[0])
            key = (f, t)
            if key not in iface_lookup:
                raise ValueError(
                    f"line {line.name!r} connects {line.region_from!r} → "
                    f"{line.region_to!r} but no matching interface exists"
                )
            line_iface.append(iface_lookup[key])

        def _stack(rows, n_ent):
            if not rows:
                return np.zeros((0, n_t), dtype=float)
            return np.vstack(rows)

        return cls(
            n_timesteps=n_t,
            region_names=region_names,
            load=load,
            gen_names=gen_names,
            gen_categories=gen_cats,
            gen_region=np.asarray(gen_region, dtype=int),
            gen_capacity=_stack(gen_cap, len(gen_names)),
            gen_failure=_stack(gen_fail, len(gen_names)),
            gen_repair=_stack(gen_repair, len(gen_names)),
            stor_names=stor_names,
            stor_categories=stor_cats,
            stor_region=np.asarray(stor_region, dtype=int),
            stor_charge_capacity=_stack(s_ch, len(stor_names)),
            stor_discharge_capacity=_stack(s_dis, len(stor_names)),
            stor_energy_capacity=_stack(s_en, len(stor_names)),
            stor_charge_efficiency=_stack(s_che, len(stor_names)),
            stor_discharge_efficiency=_stack(s_dise, len(stor_names)),
            stor_carryover_efficiency=_stack(s_coe, len(stor_names)),
            stor_failure=_stack(s_fail, len(stor_names)),
            stor_repair=_stack(s_repair, len(stor_names)),
            stor_initial_soc=np.asarray(s_soc, dtype=float),
            interface_from=np.asarray(if_from, dtype=int),
            interface_to=np.asarray(if_to, dtype=int),
            interface_forward=_stack(if_fwd, len(if_from)),
            interface_backward=_stack(if_bwd, len(if_from)),
            line_names=line_names,
            line_categories=line_cats,
            line_from=np.asarray(line_from, dtype=int),
            line_to=np.asarray(line_to, dtype=int),
            line_forward=_stack(line_fwd, len(line_names)),
            line_backward=_stack(line_bwd, len(line_names)),
            line_failure=_stack(line_fail, len(line_names)),
            line_repair=_stack(line_repair, len(line_names)),
            line_interface=np.asarray(line_iface, dtype=int),
            timestep_length=timestep_length,
            timestep_unit=timestep_unit,
            start_timestamp=start_timestamp,
            name=name,
        )

    @classmethod
    def from_pras(cls, path: Union[str, os.PathLike]) -> "SystemModel":
        """Load a PRAS ``.pras`` HDF5 file."""
        h5py = _require_h5py()
        path = os.path.expanduser(str(path))
        with h5py.File(path, "r") as f:
            attrs = {}
            for k, v in f.attrs.items():
                if isinstance(v, (bytes, np.bytes_)):
                    attrs[k] = _as_str(v)
                elif isinstance(v, str):
                    attrs[k] = v
                else:
                    attrs[k] = v
            missing = [k for k in _REQUIRED_ATTRS if k not in attrs]
            if missing:
                raise ValueError(
                    f"{path} is not a PRAS SystemModel file "
                    f"(missing attributes {missing})"
                )
            n_t = int(attrs["timestep_count"])
            if "regions" not in f:
                raise ValueError(f"{path} has no regions group")
            region_rows = _decode_core(f["regions/_core"])
            region_names = [r["name"] for r in region_rows]
            n_r = len(region_names)
            load = _entity_time(f["regions/load"][()], n_t, n_r).astype(float)

            gen_names, gen_cats, gen_region = [], [], []
            gen_cap = gen_fail = gen_repair = np.zeros((0, n_t))
            if "generators" in f:
                rows = _decode_core(f["generators/_core"])
                gen_names = [r["name"] for r in rows]
                gen_cats = [r.get("category", "-") for r in rows]
                gen_region = [region_names.index(r["region"]) for r in rows]
                n_g = len(gen_names)
                gen_cap = _entity_time(f["generators/capacity"][()], n_t, n_g).astype(
                    float
                )
                gen_fail = _entity_time(
                    f["generators/failureprobability"][()], n_t, n_g
                ).astype(float)
                gen_repair = _entity_time(
                    f["generators/repairprobability"][()], n_t, n_g
                ).astype(float)

            stor_names, stor_cats, stor_region = [], [], []
            zeros = np.zeros((0, n_t))
            s_ch = s_dis = s_en = s_che = s_dise = s_coe = s_fail = s_repair = zeros
            s_soc = np.zeros(0)
            if "storages" in f:
                rows = _decode_core(f["storages/_core"])
                stor_names = [r["name"] for r in rows]
                stor_cats = [r.get("category", "storage") for r in rows]
                stor_region = [region_names.index(r["region"]) for r in rows]
                n_s = len(stor_names)
                s_ch = _entity_time(f["storages/chargecapacity"][()], n_t, n_s).astype(
                    float
                )
                s_dis = _entity_time(
                    f["storages/dischargecapacity"][()], n_t, n_s
                ).astype(float)
                s_en = _entity_time(f["storages/energycapacity"][()], n_t, n_s).astype(
                    float
                )
                s_che = _entity_time(
                    f["storages/chargeefficiency"][()], n_t, n_s
                ).astype(float)
                s_dise = _entity_time(
                    f["storages/dischargeefficiency"][()], n_t, n_s
                ).astype(float)
                s_coe = _entity_time(
                    f["storages/carryoverefficiency"][()], n_t, n_s
                ).astype(float)
                s_fail = _entity_time(
                    f["storages/failureprobability"][()], n_t, n_s
                ).astype(float)
                s_repair = _entity_time(
                    f["storages/repairprobability"][()], n_t, n_s
                ).astype(float)
                if "initialsoc" in f["storages"]:
                    s_soc = np.asarray(f["storages/initialsoc"][()], dtype=float)
                    if s_soc.ndim > 1:
                        s_soc = s_soc.reshape(-1)[:n_s]
                else:
                    s_soc = np.zeros(n_s, dtype=float)

            # generatorstorages contribute their inflow as available generation
            if "generatorstorages" in f:
                rows = _decode_core(f["generatorstorages/_core"])
                n_gs = len(rows)
                inflow = _entity_time(
                    f["generatorstorages/inflow"][()], n_t, n_gs
                ).astype(float)
                gs_fail = _entity_time(
                    f["generatorstorages/failureprobability"][()], n_t, n_gs
                ).astype(float)
                gs_repair = _entity_time(
                    f["generatorstorages/repairprobability"][()], n_t, n_gs
                ).astype(float)
                for i, r in enumerate(rows):
                    gen_names.append(r["name"])
                    gen_cats.append(r.get("category", "generatorstorage"))
                    gen_region.append(region_names.index(r["region"]))
                if n_gs:
                    gen_cap = np.vstack([gen_cap, inflow]) if gen_cap.size else inflow
                    gen_fail = (
                        np.vstack([gen_fail, gs_fail]) if gen_fail.size else gs_fail
                    )
                    gen_repair = (
                        np.vstack([gen_repair, gs_repair])
                        if gen_repair.size
                        else gs_repair
                    )

            if_from = if_to = np.zeros(0, dtype=int)
            if_fwd = if_bwd = np.zeros((0, n_t))
            if "interfaces" in f:
                rows = _decode_core(f["interfaces/_core"])
                if_from = np.asarray(
                    [region_names.index(r["region_from"]) for r in rows], dtype=int
                )
                if_to = np.asarray(
                    [region_names.index(r["region_to"]) for r in rows], dtype=int
                )
                n_i = len(rows)
                if_fwd = _entity_time(
                    f["interfaces/forwardcapacity"][()], n_t, n_i
                ).astype(float)
                if_bwd = _entity_time(
                    f["interfaces/backwardcapacity"][()], n_t, n_i
                ).astype(float)

            line_names, line_cats = [], []
            line_from = line_to = line_iface = np.zeros(0, dtype=int)
            line_fwd = line_bwd = line_fail = line_repair = np.zeros((0, n_t))
            if "lines" in f:
                rows = _decode_core(f["lines/_core"])
                line_names = [r["name"] for r in rows]
                line_cats = [r.get("category", "-") for r in rows]
                line_from = np.asarray(
                    [region_names.index(r["region_from"]) for r in rows], dtype=int
                )
                line_to = np.asarray(
                    [region_names.index(r["region_to"]) for r in rows], dtype=int
                )
                n_l = len(rows)
                line_fwd = _entity_time(
                    f["lines/forwardcapacity"][()], n_t, n_l
                ).astype(float)
                line_bwd = _entity_time(
                    f["lines/backwardcapacity"][()], n_t, n_l
                ).astype(float)
                line_fail = _entity_time(
                    f["lines/failureprobability"][()], n_t, n_l
                ).astype(float)
                line_repair = _entity_time(
                    f["lines/repairprobability"][()], n_t, n_l
                ).astype(float)
                lookup = {
                    (int(f_), int(t_)): i
                    for i, (f_, t_) in enumerate(zip(if_from, if_to))
                }
                for (f_, t_), i in list(lookup.items()):
                    lookup.setdefault((t_, f_), i)
                line_iface = np.asarray(
                    [lookup[(int(f_), int(t_))] for f_, t_ in zip(line_from, line_to)],
                    dtype=int,
                )

            extra = {
                k: _as_str(v) if isinstance(v, (bytes, np.bytes_, str)) else str(v)
                for k, v in attrs.items()
                if k not in _REQUIRED_ATTRS
            }
            return cls(
                n_timesteps=n_t,
                region_names=region_names,
                load=load,
                gen_names=gen_names,
                gen_categories=gen_cats,
                gen_region=np.asarray(gen_region, dtype=int),
                gen_capacity=gen_cap,
                gen_failure=gen_fail,
                gen_repair=gen_repair,
                stor_names=stor_names,
                stor_categories=stor_cats,
                stor_region=np.asarray(stor_region, dtype=int),
                stor_charge_capacity=s_ch,
                stor_discharge_capacity=s_dis,
                stor_energy_capacity=s_en,
                stor_charge_efficiency=s_che,
                stor_discharge_efficiency=s_dise,
                stor_carryover_efficiency=s_coe,
                stor_failure=s_fail,
                stor_repair=s_repair,
                stor_initial_soc=s_soc,
                interface_from=if_from,
                interface_to=if_to,
                interface_forward=if_fwd,
                interface_backward=if_bwd,
                line_names=line_names,
                line_categories=line_cats,
                line_from=line_from,
                line_to=line_to,
                line_forward=line_fwd,
                line_backward=line_bwd,
                line_failure=line_fail,
                line_repair=line_repair,
                line_interface=line_iface,
                timestep_length=int(attrs["timestep_length"]),
                timestep_unit=_as_str(attrs["timestep_unit"]),
                power_unit=_as_str(attrs["power_unit"]),
                energy_unit=_as_str(attrs["energy_unit"]),
                start_timestamp=_as_str(attrs["start_timestamp"]),
                pras_dataversion=_as_str(attrs["pras_dataversion"]),
                attrs=extra,
                name=os.path.splitext(os.path.basename(path))[0],
            )

    def to_pras(self, path: Union[str, os.PathLike], compression: int = 1) -> str:
        """Write this system as a PRAS ``.pras`` HDF5 file (v0.7 layout)."""
        h5py = _require_h5py()
        path = os.path.expanduser(str(path))
        n_t = self.n_timesteps
        with h5py.File(path, "w") as f:
            f.attrs["pras_dataversion"] = np.bytes_(_WRITE_VERSION)
            f.attrs["start_timestamp"] = np.bytes_(self.start_timestamp)
            f.attrs["timestep_count"] = np.int64(n_t)
            f.attrs["timestep_length"] = np.int64(self.timestep_length)
            f.attrs["timestep_unit"] = np.bytes_(self.timestep_unit)
            f.attrs["power_unit"] = np.bytes_(self.power_unit)
            f.attrs["energy_unit"] = np.bytes_(self.energy_unit)
            for k, v in self.attrs.items():
                f.attrs[k] = np.bytes_(str(v))

            g = f.create_group("regions")
            g.create_dataset(
                "_core",
                data=_encode_core(
                    [{"name": n} for n in self.region_names], ["name"], _STRING_LENGTH
                ),
            )
            _write_matrix(g, "load", self.load, compression)

            if self.n_generators:
                g = f.create_group("generators")
                g.create_dataset(
                    "_core",
                    data=_encode_core(
                        [
                            {
                                "name": n,
                                "category": c,
                                "region": self.region_names[int(r)],
                            }
                            for n, c, r in zip(
                                self.gen_names, self.gen_categories, self.gen_region
                            )
                        ],
                        ["name", "category", "region"],
                        _STRING_LENGTH,
                    ),
                )
                _write_matrix(
                    g, "capacity", self.gen_capacity, compression, integer=True
                )
                _write_matrix(g, "failureprobability", self.gen_failure, compression)
                _write_matrix(g, "repairprobability", self.gen_repair, compression)

            if self.n_storages:
                g = f.create_group("storages")
                g.create_dataset(
                    "_core",
                    data=_encode_core(
                        [
                            {
                                "name": n,
                                "category": c,
                                "region": self.region_names[int(r)],
                            }
                            for n, c, r in zip(
                                self.stor_names, self.stor_categories, self.stor_region
                            )
                        ],
                        ["name", "category", "region"],
                        _STRING_LENGTH,
                    ),
                )
                _write_matrix(
                    g,
                    "chargecapacity",
                    self.stor_charge_capacity,
                    compression,
                    integer=True,
                )
                _write_matrix(
                    g,
                    "dischargecapacity",
                    self.stor_discharge_capacity,
                    compression,
                    integer=True,
                )
                _write_matrix(
                    g,
                    "energycapacity",
                    self.stor_energy_capacity,
                    compression,
                    integer=True,
                )
                _write_matrix(
                    g, "chargeefficiency", self.stor_charge_efficiency, compression
                )
                _write_matrix(
                    g,
                    "dischargeefficiency",
                    self.stor_discharge_efficiency,
                    compression,
                )
                _write_matrix(
                    g,
                    "carryoverefficiency",
                    self.stor_carryover_efficiency,
                    compression,
                )
                _write_matrix(g, "failureprobability", self.stor_failure, compression)
                _write_matrix(g, "repairprobability", self.stor_repair, compression)

            # Spec: interfaces and lines must both be present or both omitted.
            if self.n_interfaces:
                g = f.create_group("interfaces")
                g.create_dataset(
                    "_core",
                    data=_encode_core(
                        [
                            {
                                "region_from": self.region_names[int(a)],
                                "region_to": self.region_names[int(b)],
                            }
                            for a, b in zip(self.interface_from, self.interface_to)
                        ],
                        ["region_from", "region_to"],
                        _STRING_LENGTH,
                    ),
                )
                _write_matrix(
                    g,
                    "forwardcapacity",
                    self.interface_forward,
                    compression,
                    integer=True,
                )
                _write_matrix(
                    g,
                    "backwardcapacity",
                    self.interface_backward,
                    compression,
                    integer=True,
                )

                # Synthesize a perfect line per interface when the in-memory
                # model has interface limits but no explicit lines.
                if self.n_lines:
                    names = self.line_names
                    cats = self.line_categories
                    lf, lt = self.line_from, self.line_to
                    lfwd, lbwd = self.line_forward, self.line_backward
                    lfail, lrep = self.line_failure, self.line_repair
                else:
                    names = [
                        f"{self.region_names[int(a)]}->{self.region_names[int(b)]}"
                        for a, b in zip(self.interface_from, self.interface_to)
                    ]
                    cats = ["-"] * self.n_interfaces
                    lf, lt = self.interface_from, self.interface_to
                    lfwd, lbwd = self.interface_forward, self.interface_backward
                    lfail = np.zeros_like(lfwd)
                    lrep = np.ones_like(lfwd)

                g = f.create_group("lines")
                g.create_dataset(
                    "_core",
                    data=_encode_core(
                        [
                            {
                                "name": n,
                                "category": c,
                                "region_from": self.region_names[int(a)],
                                "region_to": self.region_names[int(b)],
                            }
                            for n, c, a, b in zip(names, cats, lf, lt)
                        ],
                        ["name", "category", "region_from", "region_to"],
                        _STRING_LENGTH,
                    ),
                )
                _write_matrix(g, "forwardcapacity", lfwd, compression, integer=True)
                _write_matrix(g, "backwardcapacity", lbwd, compression, integer=True)
                _write_matrix(g, "failureprobability", lfail, compression)
                _write_matrix(g, "repairprobability", lrep, compression)
        return path


def _write_matrix(
    group, name: str, arr: np.ndarray, compression: int, integer: bool = False
):
    """Write an entity-major array as a timestep-major HDF5 dataset."""
    data = np.asarray(arr)
    if data.ndim != 2:
        data = np.atleast_2d(data)
    on_disk = np.ascontiguousarray(data.T)  # (timesteps, entities)
    if integer:
        on_disk = np.rint(on_disk).astype(np.int64)
    else:
        on_disk = on_disk.astype(np.float64)
    kwargs = {}
    if compression and on_disk.size:
        kwargs["compression"] = "gzip"
        kwargs["compression_opts"] = int(compression)
    group.create_dataset(name, data=on_disk, **kwargs)


def _infer_horizon(values: Iterable[ArrayLike]) -> int:
    for v in values:
        arr = np.asarray(v)
        if arr.ndim == 1 and arr.size > 1:
            return int(arr.size)
        if arr.ndim == 2:
            return int(arr.shape[-1])
    return 1


def _require_h5py():
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading or writing .pras files requires h5py. "
            'Install the PRAS extra: pip install "nlr-gat[pras]"'
        ) from exc
    return h5py


def fail_repair(
    for_rate: float, mttr_hours: float, dt_hours: float
) -> tuple[float, float]:
    """Convert a forced-outage rate and MTTR into per-timestep λ, μ."""
    f = min(0.99, max(0.0, float(for_rate)))
    mttr = max(float(dt_hours), float(mttr_hours), 1e-9)
    mttf = mttr if f >= 0.999 else mttr * ((1.0 - f) / max(f, 1e-6))
    fail_p = 1.0 - np.exp(-dt_hours / mttf)
    repair_p = 1.0 - np.exp(-dt_hours / mttr)
    return float(fail_p), float(repair_p)
