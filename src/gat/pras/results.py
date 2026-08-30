"""Load PRAS shortfall exports produced by ``PRASFiles.saveshortfall``.

PRAS.jl writes a ``pras_results.json`` (see NatLabRockies/PRAS
``PRASFiles.jl/src/Results/write.jl``). This module reads that JSON and
exposes LOLE / EUE / NEUE / shortfall as pandas objects. It does not run
Sequential Monte Carlo.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import pandas as pd

GroupBy = Union[str, Sequence[str], None]


def _as_metric(value: Any) -> tuple[float, float]:
    if isinstance(value, dict):
        return float(value.get("mean", 0.0)), float(value.get("stderror", 0.0) or 0.0)
    return float(value), 0.0


def _parse_timestamps(values: Sequence[Any]) -> pd.DatetimeIndex:
    if not values:
        return pd.DatetimeIndex([])
    return pd.to_datetime(list(values), utc=True, errors="coerce")


@dataclass
class Metric:
    """Point estimate and sampling standard error from PRAS."""

    mean: float
    stderror: float = 0.0

    def __float__(self) -> float:
        return float(self.mean)


@dataclass
class RegionResult:
    name: str
    eue: Metric
    lole: Metric
    neue: Metric
    load: list[float]
    peak_load: float
    capacity: dict[str, list[float]]
    shortfall_mean: list[float]
    shortfall_timestamps: pd.DatetimeIndex


@dataclass
class ShortfallExport:
    """System-level shortfall export from ``pras_results.json``."""

    num_samples: int
    timestamps: pd.DatetimeIndex
    eue: Metric
    lole: Metric
    neue: Metric
    regions: list[RegionResult]
    timestep_unit: str = "h"
    timestep_length: int = 1
    power_unit: str = "MW"
    energy_unit: str = "MWh"
    attributes: dict[str, str] | None = None
    path: str | None = None

    @property
    def region_names(self) -> list[str]:
        return [r.name for r in self.regions]

    def region(self, name: str) -> RegionResult:
        for r in self.regions:
            if r.name == name:
                return r
        raise KeyError(f"unknown region {name!r}; have {self.region_names}")

    def lole_value(self, region: Optional[str] = None) -> float:
        return float(self.region(region).lole if region else self.lole)

    def eue_value(self, region: Optional[str] = None) -> float:
        return float(self.region(region).eue if region else self.eue)

    def neue_value(self, region: Optional[str] = None) -> float:
        return float(self.region(region).neue if region else self.neue)

    def shortfall_frame(self, group_by: GroupBy = None) -> pd.DataFrame:
        keys = _normalize_group_by(group_by)
        ts = self.timestamps
        if not keys:
            sys_sf = None
            for r in self.regions:
                series = pd.Series(r.shortfall_mean, index=ts[: len(r.shortfall_mean)])
                sys_sf = (
                    series if sys_sf is None else sys_sf.add(series, fill_value=0.0)
                )
            if sys_sf is None:
                return pd.DataFrame(columns=["shortfall_mean"])
            return pd.DataFrame({"shortfall_mean": sys_sf})
        if keys == ["region"]:
            rows = [
                {
                    "region": r.name,
                    "eue": r.eue.mean,
                    "eue_stderror": r.eue.stderror,
                    "lole": r.lole.mean,
                    "lole_stderror": r.lole.stderror,
                    "neue": r.neue.mean,
                    "peak_load": r.peak_load,
                }
                for r in self.regions
            ]
            return pd.DataFrame(rows).set_index("region")
        if "region" in keys and ("timestep" in keys or "time" in keys):
            records = []
            for r in self.regions:
                index = ts[: len(r.shortfall_mean)]
                for t, val in zip(index, r.shortfall_mean):
                    records.append(
                        {"timestamp": t, "region": r.name, "shortfall_mean": val}
                    )
            return pd.DataFrame(records)
        # timestep columns by region
        data = {}
        for r in self.regions:
            data[r.name] = pd.Series(
                r.shortfall_mean, index=ts[: len(r.shortfall_mean)]
            )
        return pd.DataFrame(data)

    def query(self, metric: str, group_by: GroupBy = None) -> pd.DataFrame:
        metric = metric.lower()
        if metric in {"shortfall", "eue", "lole", "neue"}:
            if metric != "shortfall" and _normalize_group_by(group_by) == ["region"]:
                return self.shortfall_frame(group_by=group_by)
            if metric == "shortfall":
                return self.shortfall_frame(group_by=group_by)
            frame = self.shortfall_frame(group_by="region")
            col = {"eue": "eue", "lole": "lole", "neue": "neue"}[metric]
            return (
                frame[[col, f"{col}_stderror"]]
                if f"{col}_stderror" in frame
                else frame[[col]]
            )
        raise ValueError(
            f"unknown metric {metric!r}; expected shortfall, eue, lole, or neue"
        )


def load_shortfall(path: Union[str, os.PathLike]) -> ShortfallExport:
    """Load a ``pras_results.json`` file or a ``saveshortfall`` directory."""
    path = os.path.expanduser(str(path))
    json_path = _resolve_results_json(path)
    with open(json_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict) or "eue" not in raw or "lole" not in raw:
        raise ValueError(
            f"{json_path} is not a PRAS shortfall export "
            "(expected pras_results.json from PRASFiles.saveshortfall)"
        )
    params = raw.get("type_params") or {}
    timestamps = _parse_timestamps(raw.get("timestamps") or [])
    regions = []
    for row in raw.get("region_results") or []:
        eue_m, eue_se = _as_metric(row.get("eue", {}))
        lole_m, lole_se = _as_metric(row.get("lole", {}))
        neue_m, neue_se = _as_metric(row.get("neue", {}))
        regions.append(
            RegionResult(
                name=str(row.get("name", "")),
                eue=Metric(eue_m, eue_se),
                lole=Metric(lole_m, lole_se),
                neue=Metric(neue_m, neue_se),
                load=[float(x) for x in (row.get("load") or [])],
                peak_load=float(row.get("peak_load") or 0.0),
                capacity={
                    str(k): [float(v) for v in (vals or [])]
                    for k, vals in (row.get("capacity") or {}).items()
                },
                shortfall_mean=[float(x) for x in (row.get("shortfall_mean") or [])],
                shortfall_timestamps=_parse_timestamps(
                    row.get("shortfall_timestamps") or []
                ),
            )
        )
    eue_m, eue_se = _as_metric(raw.get("eue", {}))
    lole_m, lole_se = _as_metric(raw.get("lole", {}))
    neue_m, neue_se = _as_metric(raw.get("neue", {}))
    attrs = raw.get("sys_attributes") or {}
    return ShortfallExport(
        num_samples=int(raw.get("num_samples") or 0),
        timestamps=timestamps,
        eue=Metric(eue_m, eue_se),
        lole=Metric(lole_m, lole_se),
        neue=Metric(neue_m, neue_se),
        regions=regions,
        timestep_unit=str(params.get("T") or "h"),
        timestep_length=int(params.get("L") or 1),
        power_unit=str(params.get("P") or "MW"),
        energy_unit=str(params.get("E") or "MWh"),
        attributes={str(k): str(v) for k, v in attrs.items()} if attrs else {},
        path=json_path,
    )


def _resolve_results_json(path: str) -> str:
    if os.path.isdir(path):
        candidate = os.path.join(path, "pras_results.json")
        if os.path.isfile(candidate):
            return candidate
        jsons = [
            os.path.join(path, name)
            for name in sorted(os.listdir(path))
            if name.endswith(".json")
        ]
        if len(jsons) == 1:
            return jsons[0]
        nested = []
        for root, _dirs, files in os.walk(path):
            if "pras_results.json" in files:
                nested.append(os.path.join(root, "pras_results.json"))
        if len(nested) == 1:
            return nested[0]
        raise FileNotFoundError(
            f"no pras_results.json under {path}; pass the file written by "
            "PRASFiles.saveshortfall"
        )
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def _normalize_group_by(group_by: GroupBy) -> list[str]:
    if group_by is None:
        return []
    if isinstance(group_by, str):
        keys = [group_by]
    else:
        keys = list(group_by)
    alias = {
        "gen_area": "region",
        "area": "region",
        "regions": "region",
        "region": "region",
        "timestep": "timestep",
        "time": "timestep",
        "month": "month",
    }
    out = []
    for k in keys:
        mapped = alias.get(k.lower())
        if mapped is None:
            raise ValueError(f"unknown group_by key {k!r}; expected region or timestep")
        out.append(mapped)
    return out
