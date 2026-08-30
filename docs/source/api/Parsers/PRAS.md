# PRAS

PRAS stores a `SystemModel` in a single HDF5 file, conventionally given
a `.pras` extension. GAT reads and writes that layout from
`gat.pras.SystemModel` and runs a pure-Python Sequential Monte Carlo
through `PrasScenario.assess`.

On-disk arrays are timestep-major (C-order `(n_timesteps, n_entities)`);
GAT keeps them entity-major in memory. See the
[PRAS SystemModel HDF5 spec](https://github.com/NatLabRockies/PRAS/blob/main/docs/src/SystemModel_HDF5_spec.md)
for the group / dataset contract.

```{eval-rst}
.. automodule:: gat.pras.system
    :members:
    :noindex:

```
