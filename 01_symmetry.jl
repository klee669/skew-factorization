using LinearAlgebra
using Nemo
using SkewFactorizationImplicitization

exact_summary(s) = (; s.n, s.r, s.generic_rank, s.accepted_samples, s.stable, verify_natural_continuous_generators(s)...)

# Exact sampling
sym32 = symmetry_lie_algebra(3, 2; verbose=false);
exact_summary(sym32)
sym42 = symmetry_lie_algebra(4, 2; verbose=false);
exact_summary(sym42)
sym33 = symmetry_lie_algebra(3, 3; verbose=false);
exact_summary(sym33)
sym43 = symmetry_lie_algebra(4, 3; verbose=false);
exact_summary(sym43)
sym44 = symmetry_lie_algebra(4, 4; verbose=false);
exact_summary(sym44)
@assert map(s -> size(s.basis, 2), (sym32, sym42, sym33, sym43, sym44)) == (17, 52, 10, 17, 16)

transpose43 = matrix(QQ, 256, 1, [QQ((a, b) == (j, i)) for i in 1:4 for j in 1:4 for a in 1:4 for b in 1:4]);
natural43 = natural_continuous_generators(4, 3);
(transpose_in_sampled_kernel=iszero(sym43.constraints * transpose43), enlarged_dimension=rank(hcat(natural43, transpose43)))

# Float64 runs
sym52 = symmetry_dimension_float(5, 2; method=:qr, verbose_every=0);
(dimension=sym52.symmetry_dimension, gap=(sym52.smallest_nonzero_ratio, sym52.largest_zero_ratio))

# Palmetto: select a case, then run the two lines below.
symmetry_jobs = ((6, 2, 601), (7, 2, 701), (8, 2, 801), (6, 3, 603));
n, r, seed = symmetry_jobs[1];
large_symmetry = symmetry_dimension_float(n, r; method=:qr, seed, samples=0, verbose_every=50);
(dimension=large_symmetry.symmetry_dimension, gap=(large_symmetry.smallest_nonzero_ratio, large_symmetry.largest_zero_ratio))
