The `asm` module implements the adaptive string method (ASM) for locating the
minimum free-energy path connecting two states in collective-variable space.
The path is discretized into $N \ge 2$ nodes, and each replica of a
multi-replica simulation is restrained to one node, typically with replica
exchange performed by the MD code. Distances along the path are measured with a
mass-weighted metric tensor updated on the fly from CV gradients and atomic
masses. This allows CVs of different nature to be combined.

A complete calculation proceeds in two stages. First, [ASM](ASM.md) optimizes
the string together with adaptive node positions and force constants for
uniform sampling along the path. Second, [FUNCPATHASM](FUNCPATHASM.md)
evaluates path collective variables along the converged string, enabling
umbrella sampling and free-energy reconstruction (for instance with
[RESTRAINT](RESTRAINT.md)).

## Installation

This module is not compiled by default. Add `--enable-modules=asm` to
`./configure` when building PLUMED.
