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

## Differences from the original implementation

The method was first implemented in the sander program of AmberTools. The
evolution equations for the nodes, their positions, and their force constants
are unchanged here, except for the lower limit of the force constants in row 10
(see [ASM](ASM.md) for the exact update rules). The
deviations from that implementation and their reasons are listed below.

| # | Original | Here | Reason |
|---|---|---|---|
| 1 | CVs defined in a separate file, with angles in degrees | Any scalar PLUMED CV, with angles in radians | Standard PLUMED input (convert angles in old initial strings) |
| 2 | `box` keyword limits CV values | Not available | Periodic CVs wrap in their domain, and [UPPER_WALLS](UPPER_WALLS.md) and [LOWER_WALLS](LOWER_WALLS.md) can limit the CV, though not the node |
| 3 | String method exchanges nodes between replicas, forced when two nodes are very close | Each replica keeps its node, while the MD code exchanges coordinates | Forced exchanges break detailed balance |
| 4 | Bias energy not reported while the string moves | Reported via the `bias` component | Needed for replica exchange and reweighting |
| 5 | First preparation step applies full force | Restraint starts from zero | Avoids a large initial force |
| 6 | `force_constant_d=0` is ignored | Disables the orthogonal force and orthogonal node motion | Honors the input value |
| 7 | `string_move=.false.` applies the bias to the path CV | `FIXED_STRING` keeps the node restraint without moving the string | Use [FUNCPATHASM](FUNCPATHASM.md) and [RESTRAINT](RESTRAINT.md) for umbrella sampling |
| 8 | Initial string file can also provide node positions, force constants, and metric tensors | `GUESS_FILE` reads only the string coordinates | `STATE_RFILE` restores the complete state |
| 9 | Restart needs the step and parameters in the input and resets averages | Complete state is saved in `.ck` or [CHECKPOINT](CHECKPOINT.md) | Continuation reproduces the uninterrupted run |
| 10 | Force constants can become negative | Set to zero when they would become negative | A negative constant pushes the replica away from its node |
| 11 | Spline undefined for two or three nodes | Tangents use finite differences for $N < 4$ | Enables short strings |
| 12 | `force_gamma`, named as friction despite being a time | `FORCE_TAU` (same 5 ps default) | Name matches the physical quantity |
| 13 | Averaged string, free-energy profile, and stopping criterion handled inside the string method | Performed after the run, using [FUNCPATHASM](FUNCPATHASM.md) | One action per task |
| 14 | Replica `.dat` files also store node coordinates and drifts | `NODE.dat` writes only the CVs | Node coordinates are in the `.string` files |
| 15 | Tangent spline takes the moved nodes at the distances along the string that they had before the move | At their new positions | The distances match the coordinates of the nodes |
