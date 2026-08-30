"""Sequential Monte Carlo resource-adequacy engine.

Two-state Markov outages, greedy multi-pass interface transfer (a
pipe-and-bubble stand-in for PRAS.jl's min-cost flow), and time-to-go
storage dispatch (Evans et al. 2019): longest-duration units discharge
and charge first. Cross-charging is not permitted.

Not bit-identical to PRAS.jl — different RNG and a greedy transfer
heuristic rather than MinCostFlows.jl.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .results import AssessResult
from .system import SystemModel

EPS = 1e-9
_SAMPLE_STRIDE = 104729


def sequential_monte_carlo(
    system: SystemModel,
    samples: int = 1000,
    seed: int = 1,
    results: Sequence[str] = ("shortfall",),
) -> AssessResult:
    """Run sequential Monte Carlo on ``system``.

    Parameters
    ----------
    system:
        In-memory :class:`~gat.pras.system.SystemModel`.
    samples:
        Number of chronological replications.
    seed:
        Seed for ``numpy.random.Generator(PCG64)``. Sample ``s`` is drawn
        from stream ``seed + s * 104729``.
    results:
        Names of extra traces to retain. Always computes shortfall.
        Supported: ``"shortfall"``, ``"flow"``, ``"storage_energy"``.
    """
    samples = max(1, int(samples))
    want = {str(r).lower() for r in results}
    n_t = system.n_timesteps
    n_r = system.n_regions
    n_u = system.n_generators
    n_s = system.n_storages
    n_i = system.n_interfaces
    n_l = system.n_lines
    dt = system.timestep_hours

    load = np.asarray(system.load, dtype=float)
    gen_cap = np.asarray(system.gen_capacity, dtype=float)
    gen_fail = np.asarray(system.gen_failure, dtype=float)
    gen_repair = np.asarray(system.gen_repair, dtype=float)
    gen_region = np.asarray(system.gen_region, dtype=int)

    stor_ch = np.asarray(system.stor_charge_capacity, dtype=float)
    stor_dis = np.asarray(system.stor_discharge_capacity, dtype=float)
    stor_en = np.asarray(system.stor_energy_capacity, dtype=float)
    stor_che = np.asarray(system.stor_charge_efficiency, dtype=float)
    stor_dise = np.asarray(system.stor_discharge_efficiency, dtype=float)
    stor_coe = np.asarray(system.stor_carryover_efficiency, dtype=float)
    stor_fail = np.asarray(system.stor_failure, dtype=float)
    stor_repair = np.asarray(system.stor_repair, dtype=float)
    stor_region = np.asarray(system.stor_region, dtype=int)
    stor_soc0 = np.asarray(system.stor_initial_soc, dtype=float)

    if_from = np.asarray(system.interface_from, dtype=int)
    if_to = np.asarray(system.interface_to, dtype=int)
    if_fwd = np.asarray(system.interface_forward, dtype=float)
    if_bwd = np.asarray(system.interface_backward, dtype=float)

    line_from = np.asarray(system.line_from, dtype=int)
    line_to = np.asarray(system.line_to, dtype=int)
    line_fwd = np.asarray(system.line_forward, dtype=float)
    line_bwd = np.asarray(system.line_backward, dtype=float)
    line_fail = np.asarray(system.line_failure, dtype=float)
    line_repair = np.asarray(system.line_repair, dtype=float)
    line_iface = np.asarray(system.line_interface, dtype=int)

    shortfall = np.zeros((samples, n_t, n_r), dtype=float)
    flow = (
        np.zeros((samples, n_t, n_i), dtype=float) if ("flow" in want and n_i) else None
    )
    storage_energy = (
        np.zeros((samples, n_t, n_s), dtype=float)
        if ("storage_energy" in want and n_s)
        else None
    )

    # Pre-compute storage dispatch order (static duration ranking).
    if n_s:
        duration = np.divide(
            stor_en.max(axis=1),
            np.maximum(stor_dis.max(axis=1), EPS),
        )
        stor_order = np.argsort(-duration)
    else:
        stor_order = np.zeros(0, dtype=int)

    for s in range(samples):
        rng = np.random.Generator(np.random.PCG64(int(seed) + s * _SAMPLE_STRIDE))
        avail_u = np.ones(n_u, dtype=bool)
        avail_s = np.ones(n_s, dtype=bool)
        avail_l = np.ones(n_l, dtype=bool)
        soc = stor_soc0 * stor_en[:, 0] if n_s else np.zeros(0, dtype=float)

        for t in range(n_t):
            if n_u:
                fail_draw = rng.random(n_u)
                repair_draw = rng.random(n_u)
                down = avail_u & (fail_draw < gen_fail[:, t])
                up = (~avail_u) & (repair_draw < gen_repair[:, t])
                avail_u = (avail_u & ~down) | up
            if n_s:
                fail_draw = rng.random(n_s)
                repair_draw = rng.random(n_s)
                down = avail_s & (fail_draw < stor_fail[:, t])
                up = (~avail_s) & (repair_draw < stor_repair[:, t])
                avail_s = (avail_s & ~down) | up
                soc *= stor_coe[:, t]
                soc = np.minimum(soc, stor_en[:, t])
            if n_l:
                fail_draw = rng.random(n_l)
                repair_draw = rng.random(n_l)
                down = avail_l & (fail_draw < line_fail[:, t])
                up = (~avail_l) & (repair_draw < line_repair[:, t])
                avail_l = (avail_l & ~down) | up

            surplus = np.zeros(n_r, dtype=float)
            deficit = np.zeros(n_r, dtype=float)
            for r in range(n_r):
                cap = 0.0
                if n_u:
                    mask = avail_u & (gen_region == r)
                    if np.any(mask):
                        cap = float(gen_cap[mask, t].sum())
                net = cap - float(load[r, t])
                if net >= 0:
                    surplus[r] = net
                else:
                    deficit[r] = -net

            rem_fwd, rem_bwd = _interface_remaining(
                n_i,
                n_l,
                t,
                if_fwd,
                if_bwd,
                line_fwd,
                line_bwd,
                line_iface,
                avail_l,
            )
            hour_flow = np.zeros(n_i, dtype=float)
            if n_i:
                _transfer(surplus, deficit, if_from, if_to, rem_fwd, rem_bwd, hour_flow)

            if n_s:
                _dispatch_storage(
                    stor_order,
                    avail_s,
                    stor_region,
                    stor_dis[:, t],
                    stor_ch[:, t],
                    stor_en[:, t],
                    stor_dise[:, t],
                    stor_che[:, t],
                    soc,
                    surplus,
                    deficit,
                    dt,
                )
                # Storage discharge can be exported; charge is local only
                # (no cross-charging).
                if n_i:
                    _transfer(
                        surplus, deficit, if_from, if_to, rem_fwd, rem_bwd, hour_flow
                    )

            shortfall[s, t, :] = deficit
            if flow is not None:
                flow[s, t, :] = hour_flow
            if storage_energy is not None:
                storage_energy[s, t, :] = soc

    return AssessResult(
        system=system,
        samples=samples,
        seed=int(seed),
        shortfall=shortfall,
        flow=flow,
        storage_energy=storage_energy,
    )


def _interface_remaining(
    n_i: int,
    n_l: int,
    t: int,
    if_fwd: np.ndarray,
    if_bwd: np.ndarray,
    line_fwd: np.ndarray,
    line_bwd: np.ndarray,
    line_iface: np.ndarray,
    avail_l: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if n_i == 0:
        return np.zeros(0), np.zeros(0)
    rem_fwd = if_fwd[:, t].copy()
    rem_bwd = if_bwd[:, t].copy()
    if n_l == 0:
        return rem_fwd, rem_bwd
    # Remaining interface capacity is the min of the interface rating and
    # the sum of available line ratings on that interface.
    line_fwd_avail = np.zeros(n_i)
    line_bwd_avail = np.zeros(n_i)
    for li in range(n_l):
        if not avail_l[li]:
            continue
        iface = int(line_iface[li])
        line_fwd_avail[iface] += line_fwd[li, t]
        line_bwd_avail[iface] += line_bwd[li, t]
    rem_fwd = np.minimum(rem_fwd, line_fwd_avail)
    rem_bwd = np.minimum(rem_bwd, line_bwd_avail)
    return rem_fwd, rem_bwd


def _transfer(
    surplus: np.ndarray,
    deficit: np.ndarray,
    if_from: np.ndarray,
    if_to: np.ndarray,
    rem_fwd: np.ndarray,
    rem_bwd: np.ndarray,
    flow_acc: np.ndarray,
) -> None:
    n_i = int(if_from.size)
    n_r = int(surplus.size)
    passes = max(2, n_r)
    for _ in range(passes):
        moved = 0.0
        for i in range(n_i):
            a = int(if_from[i])
            b = int(if_to[i])
            fwd = min(surplus[a], deficit[b], rem_fwd[i])
            if fwd > EPS:
                surplus[a] -= fwd
                deficit[b] -= fwd
                rem_fwd[i] -= fwd
                flow_acc[i] += fwd
                moved += fwd
            bwd = min(surplus[b], deficit[a], rem_bwd[i])
            if bwd > EPS:
                surplus[b] -= bwd
                deficit[a] -= bwd
                rem_bwd[i] -= bwd
                flow_acc[i] -= bwd
                moved += bwd
        if moved < EPS:
            break


def _dispatch_storage(
    order: np.ndarray,
    avail: np.ndarray,
    region: np.ndarray,
    dis_cap: np.ndarray,
    ch_cap: np.ndarray,
    en_cap: np.ndarray,
    dis_eff: np.ndarray,
    ch_eff: np.ndarray,
    soc: np.ndarray,
    surplus: np.ndarray,
    deficit: np.ndarray,
    dt: float,
) -> None:
    # Discharge longest-duration first into remaining local deficit.
    for i in order:
        i = int(i)
        if not avail[i]:
            continue
        r = int(region[i])
        eff = max(float(dis_eff[i]), EPS)
        power = min(float(dis_cap[i]), float(soc[i]) * eff / dt, float(deficit[r]))
        if power > EPS:
            deficit[r] -= power
            soc[i] -= power / eff * dt
            if soc[i] < 0:
                soc[i] = 0.0
    # Charge longest-duration first from remaining local surplus.
    for i in order:
        i = int(i)
        if not avail[i]:
            continue
        r = int(region[i])
        eff = max(float(ch_eff[i]), 0.2)
        room = max(0.0, float(en_cap[i]) - float(soc[i]))
        power = min(
            float(ch_cap[i]), room / (eff * dt) if dt else 0.0, float(surplus[r])
        )
        if power > EPS:
            surplus[r] -= power
            soc[i] += power * eff * dt
            if soc[i] > en_cap[i]:
                soc[i] = float(en_cap[i])
