The `asm` module implements the adaptive string method (ASM) for locating the
minimum free-energy path connecting two states in collective-variable space.
The path is discretized into $N \ge 2$ nodes, and each replica of a
multi-replica simulation is restrained to one node, typically with replica
exchange performed by the MD code. Distances along the path are measured with a
mass-weighted metric tensor updated on the fly from CV gradients and atomic
masses. This allows CVs of different nature to be combined.

## Installation

This module is not compiled by default. Add `--enable-modules=asm` to
`./configure` when building PLUMED.
