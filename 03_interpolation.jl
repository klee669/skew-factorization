using LinearAlgebra
using Nemo
using Random
using SkewFactorizationImplicitization

rank_summary(s) = (; s.columns, s.rank, s.nullity, s.smallest_nonzero_ratio, s.largest_zero_ratio)
weight_summary(s) = (; s.columns, s.blocks, s.maximum_block_size, s.kernel_blocks, s.nullity, s.minimum_nonzero_ratio, s.maximum_zero_ratio)

# Dense interpolation and rational recovery
dense32 = scan_degree_float(3, 2, 2; seed=1);
rank_summary(dense32)
kernel32 = interpolation_kernel_QQ(3, 2, 2; samples=dense32.columns + 4, seed=1);
[polynomial_string(kernel32, i) for i in 1:kernel32.nullity]

map(d -> rank_summary(scan_degree_float(3, 3, d; seed=1)), (2, 3))
kernel33 = interpolation_kernel_QQ(3, 3, 3; samples=169, seed=1);
[polynomial_string(kernel33, i) for i in 1:kernel33.nullity]

dense42 = scan_degree_float(4, 2, 2; seed=1);
rank_summary(dense42)
kernel42 = interpolation_kernel_QQ(4, 2, 2; samples=dense42.columns + 4, seed=1);
kernel42.nullity

# Characteristic-coefficient interpolation
[rank_summary(scan_conjugation_invariants(4, 4, d; seed=1 + d)) for d in 1:6]
kernel44 = conjugation_invariant_kernel_QQ(4, 4, 6; seed=7);
[invariant_polynomial_string(kernel44, i) for i in 1:kernel44.nullity]

# Determinant-pencil interpolation in (c0,c2,c4,c6)
function pencil_rows63(samples; seed=1)
    rng = MersenneTwister(seed)
    pairs = [(i, j) for i in 1:4 for j in i:4]
    rows = [determinant_pencil_invariants6(parametrization(sample_parameters_QQ(6, 3, rng), 6, 3)) for _ in 1:samples]
    exact = matrix(QQ, samples, length(pairs), [c[i]*c[j] for c in rows for (i, j) in pairs])
    float = Float64[Float64(exact[i, j]) for i in 1:samples, j in eachindex(pairs)]
    float ./= maximum(abs, float; dims=2)
    (; pairs, exact, float)
end

pencil63 = pencil_rows63(18);
pencil_svd63 = svdvals(pencil63.float);
count(>(1.0e-10 * first(pencil_svd63)), pencil_svd63)
pencil_nullity63, pencil_basis63 = Nemo.nullspace(pencil63.exact);
pencil_coefficients63 = [pencil_basis63[i, 1] for i in eachindex(pencil63.pairs)] ./ pencil_basis63[8, 1];
collect(zip(pencil63.pairs, pencil_coefficients63))
@assert pencil_nullity63 == 1 && pencil_coefficients63 == [1, 0, -2, -8, 0, 0, -4, 1, 0, 0]

# Symmetric/skew-symmetric bidegrees
blocks43 = scan_symmetric_skew_degree(4, 3, 4; seed=1);
[(b.symmetric_degree, b.skew_degree, rank_summary(b)) for b in blocks43]
@assert [b.columns for b in blocks43] == [126, 560, 1155, 1320, 715]
@assert [b.nullity for b in blocks43] == [0, 0, 15, 0, 0]
block22 = blocks43[3];
quartic_basis43 = svd(block22.evaluation).V[:, block22.rank+1:end];

# Diagonal conjugation
torus32 = scan_degree_torus_blocks(3, 2, 2; seed=63);
weight_summary(torus32)

# The column counts do not require sampling.
function weight_sizes(n, d)
    counts = Dict{NTuple{n,Int},Int}()
    for exponent in homogeneous_exponents(n^2, d)
        weight = SkewFactorizationImplicitization.conjugation_weight(exponent, n)
        counts[weight] = get(counts, weight, 0) + 1
    end
    (; columns=sum(values(counts)), blocks=length(counts), maximum_block_size=maximum(values(counts)), zero_weight_size=counts[ntuple(_ -> 0, n)])
end

sizes62 = weight_sizes(6, 4)
@assert sizes62 == (columns=82251, blocks=4251, maximum_block_size=891, zero_weight_size=891)

# Palmetto: cubic kernels and quartic weight blocks
cubic52 = scan_mu2_cubic_completeness(5; seed=1525);
(map(rank_summary, cubic52.records), cubic52.candidate.span_dimension, cubic52.cubic_kernel_complete)
cubic62 = scan_mu2_cubic_completeness(6; seed=1626);
(map(rank_summary, cubic62.records), cubic62.candidate.span_dimension, cubic62.cubic_kernel_complete)

quartic52 = scan_mu2_quartic_torus(5; seed=2545);
(weight_summary(quartic52.full), quartic52.known.span_dimension, quartic52.additional_quartic_nullity)
quartic62 = scan_mu2_quartic_torus(6; seed=2646);
(weight_summary(quartic62.full), quartic62.known.span_dimension, quartic62.additional_quartic_nullity)

# Palmetto: exploratory higher-degree jobs. Select one case at a time.
interpolation_jobs = ((5, 5, 3555), (5, 6, 3566), (5, 7, 3577), (5, 8, 3588), (6, 5, 3655), (6, 6, 3666), (6, 7, 3677));
n, d, seed = interpolation_jobs[1];
higher = scan_mu2_higher_degree_torus(n, d; seed);
(weight_summary(higher.full), higher.known.span_dimension, higher.additional_nullity)
