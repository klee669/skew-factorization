# Skew-factorization experiments

Reproduction code for computations on Zariski closures of products of skew-symmetric matrices. The Julia implementations used for the experiments are bundled in `src/`. The exact degree-formula timings are a separate experiment and are not included here.

## Run locally

Use Julia 1.12.6 with the included `Manifest.toml`. From the repository root, install the dependencies once:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

In VS Code, activate this Julia project and send statements or complete function definitions with **Shift+Enter**. For Macaulay2 (tested with 1.26.06), start a fresh session and send statements with **F11**.

| File | Computation |
|---|---|
| [`01_symmetry.jl`](01_symmetry.jl) | Infinitesimal linear symmetries from tangent constraints. |
| [`02_monodromy.jl`](02_monodromy.jl) | Numerical witness counts and trace tests on affine slices. |
| [`03_interpolation.jl`](03_interpolation.jl) | Dense and symmetry-block interpolation on sampled products, with rational recovery in selected cases. |
| [`04_exact_checks.m2`](04_exact_checks.m2) | Primality, dimension, degree, pullbacks, and other exact checks. |

See [`results/`](results/) for one recorded local run per script, with commands and outputs.

## Cluster runs

Sections marked **Palmetto** reproduce the cluster settings. Select one case at a time. The original large monodromy jobs used 32 Julia threads, 128 GB RAM, and a 72-hour Slurm limit (69-hour internal timeout). Large symmetry and interpolation jobs requested 32 cores and up to 180 GB and 240 GB RAM, respectively. Set BLAS threads separately for these runs if needed.

For two factors, the recorded monodromy counts were 18,060 at size 7 and 119,784 at size 8. The size-9 run stopped at 321,644 points; this is a partial count and can vary on reruns.

Interpolation returns candidate equations, not ideal certificates. The Macaulay2 checks for `(4,4)` and `(6,3)` verify vanishing on a generic normal form using conjugation or congruence; they do not test irreducibility.
