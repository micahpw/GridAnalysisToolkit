"""Pure-Python PRAS Sequential Monte Carlo and ``.pras`` HDF5 I/O.

This is not a Julia wrapper. ``SystemModel`` reads and writes the PRAS
``.pras`` HDF5 layout (see NatLabRockies/PRAS
``docs/src/SystemModel_HDF5_spec.md``). ``sequential_monte_carlo`` is a
faithful-enough two-state Markov + greedy transfer + time-to-go storage
engine for GAT tests and Python workflows. Results are not bit-identical
to PRAS.jl (different RNG, greedy transfer vs min-cost flow).
"""

from .results import AssessResult, ShortfallResult
from .simulate import sequential_monte_carlo
from .system import Generator, Interface, Line, Region, Storage, SystemModel

__all__ = [
    "AssessResult",
    "Generator",
    "Interface",
    "Line",
    "Region",
    "ShortfallResult",
    "Storage",
    "SystemModel",
    "sequential_monte_carlo",
]
