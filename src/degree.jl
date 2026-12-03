function polynomial_variables(n::Integer, r::Integer)
    [Variable(Symbol("p", i)) for i in 1:parameter_count(n, r)]
end

function random_integer_matrix(
    rng::AbstractRNG,
    rows::Integer,
    columns::Integer;
    bound::Integer=9,
)
    choices = [k for k in -bound:bound if k != 0]
    [rand(rng, choices) for _ in 1:rows, _ in 1:columns]
end

function random_affine_slices(rng, p, count)
    count == 0 && return eltype(p)[]
    C = random_integer_matrix(rng, count, length(p))
    c = rand(rng, -9:9, count)
    [c[k] + sum(C[k, j] * p[j] for j in eachindex(p))
     for k in 1:count]
end

"""
    degree_system(n, r; seed=1)

Construct the square system used to count a generic linear section of
`μ_r(Λ_n)`.  If `s` is the parameter count and `d` the image dimension, the
system consists of:

- `d` generic affine linear equations pulled back from the ambient matrix
  space;
- `s-d` generic affine linear slices in parameter space.

Its isolated-solution count is `fiber_slice_degree * degree(μ_r(Λ_n))`.
"""
function degree_system(n::Integer, r::Integer; seed::Integer=1)
    rng = MersenneTwister(seed)
    p = polynomial_variables(n, r)
    q = parametrization(p, n, r)
    d = table_dimension(n, r)
    s = length(p)
    d <= s || throw(ArgumentError("image dimension exceeds parameter count"))

    C = random_integer_matrix(rng, d, length(q))
    c = rand(rng, -9:9, d)
    image_equations = [
        c[k] + sum(C[k, j] * q[j] for j in eachindex(q))
        for k in 1:d
    ]
    slices = random_affine_slices(rng, p, s - d)
    equations = vcat(image_equations, slices)
    (;
        system=System(equations; variables=p),
        variables=p,
        equations,
        n,
        r,
        dimension=d,
        parameter_dimension=s,
        fiber_dimension=s - d,
        seed,
    )
end

"""
    fiber_system(n, r; seed=2, target_seed=1002)

Construct a square system containing a generic sliced fiber.  We sample a
generic parameter point `p₀`, put `q₀=φ(p₀)`, and use `d` random linear
combinations of `φ(p)-q₀` plus `s-d` parameter slices.

The square system also contains fibers over the other points where that
codimension-`d` linear space meets the image.  Therefore candidates must be
filtered by the full residual `φ(p)-q₀`; `solve_degree_experiment` does this.
"""
function fiber_system(
    n::Integer,
    r::Integer;
    seed::Integer=2,
    target_seed::Integer=1002,
)
    rng = MersenneTwister(seed)
    target_rng = MersenneTwister(target_seed)
    p = polynomial_variables(n, r)
    p0 = [
        rand(target_rng, (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5))
        for _ in eachindex(p)
    ]
    q = parametrization(p, n, r)
    q0 = parametrization(p0, n, r)
    d = table_dimension(n, r)
    s = length(p)

    C = random_integer_matrix(rng, d, length(q))
    fiber_equations = [
        sum(C[k, j] * (q[j] - q0[j]) for j in eachindex(q))
        for k in 1:d
    ]
    slices = random_affine_slices(rng, p, s - d)
    equations = vcat(fiber_equations, slices)
    (;
        system=System(equations; variables=p),
        variables=p,
        equations,
        target_parameters=p0,
        target=q0,
        n,
        r,
        dimension=d,
        parameter_dimension=s,
        fiber_dimension=s - d,
        seed,
        target_seed,
    )
end

function solution_diagnostics(result)
    paths = HomotopyContinuation.results(result)
    successful = count(HomotopyContinuation.is_success, paths)
    finite = count(
        path -> HomotopyContinuation.is_success(path) &&
                HomotopyContinuation.is_finite(path),
        paths,
    )
    nonsingular = count(
        path -> HomotopyContinuation.is_success(path) &&
                HomotopyContinuation.is_finite(path) &&
                HomotopyContinuation.is_nonsingular(path),
        paths,
    )
    successful_residuals = [
        path.residual for path in paths
        if HomotopyContinuation.is_success(path)
    ]
    max_residual = isempty(successful_residuals) ?
        NaN : maximum(successful_residuals)
    (;
        tracked=length(paths),
        successful,
        finite,
        nonsingular,
        max_residual,
    )
end

function target_fiber_solutions(result, fiber_data; tolerance=1.0e-7)
    q0 = ComplexF64.(fiber_data.target)
    accepted = Vector{Vector{ComplexF64}}()
    residuals = Float64[]
    scale = 1 + norm(q0)
    for path in HomotopyContinuation.results(result)
        HomotopyContinuation.is_success(path) &&
            HomotopyContinuation.is_finite(path) &&
            HomotopyContinuation.is_nonsingular(path) ||
            continue
        p = ComplexF64.(HomotopyContinuation.solution(path))
        residual = norm(parametrization(p, fiber_data.n, fiber_data.r) - q0)
        if residual <= tolerance * scale
            push!(accepted, p)
            push!(residuals, residual)
        end
    end
    accepted, residuals
end

"""
    solve_degree_experiment(n, r; ...)

Solve both the generic linear-section system and the sliced-fiber system.
The numerical degree candidate is

`intersection_count / fiber_slice_count`.

All reported counts use successful, finite, nonsingular paths.  Repeating
with several seeds is required before treating the result as reliable
numerical evidence.
"""
function solve_degree_experiment(
    n::Integer,
    r::Integer;
    degree_seed::Integer=1,
    fiber_seed::Integer=2,
    target_seed::Integer=1002,
    fiber_tolerance::Real=1.0e-7,
    show_progress::Bool=true,
    threading::Bool=true,
)
    degree_data = degree_system(n, r; seed=degree_seed)
    fiber_data = fiber_system(
        n, r; seed=fiber_seed, target_seed=target_seed,
    )

    degree_result = HomotopyContinuation.solve(
        degree_data.system;
        show_progress,
        threading,
    )
    fiber_result = HomotopyContinuation.solve(
        fiber_data.system;
        show_progress,
        threading,
    )

    degree_diagnostics = solution_diagnostics(degree_result)
    fiber_diagnostics = solution_diagnostics(fiber_result)
    fiber_solutions, fiber_residuals = target_fiber_solutions(
        fiber_result, fiber_data; tolerance=fiber_tolerance,
    )
    intersection_count = degree_diagnostics.nonsingular
    fiber_slice_count = length(fiber_solutions)
    degree_candidate =
        fiber_slice_count == 0 ? NaN : intersection_count / fiber_slice_count

    (;
        n,
        r,
        dimension=degree_data.dimension,
        parameter_dimension=degree_data.parameter_dimension,
        fiber_dimension=degree_data.fiber_dimension,
        intersection_count,
        fiber_slice_count,
        degree_candidate,
        degree_diagnostics,
        fiber_diagnostics,
        maximum_target_fiber_residual=isempty(fiber_residuals) ?
            NaN : maximum(fiber_residuals),
        degree_data,
        fiber_data,
        degree_result,
        fiber_result,
    )
end

function solve_ambient_equation_degree(
    equations,
    variables,
    dimension;
    seed::Integer=1,
    residual_tolerance::Real=1.0e-7,
    show_progress::Bool=true,
    threading::Bool=true,
)
    rng = MersenneTwister(seed)
    N = length(variables)
    codimension = N - dimension
    length(equations) >= codimension ||
        throw(ArgumentError("not enough equations"))

    combinations = random_integer_matrix(
        rng, codimension, length(equations); bound=7,
    )
    selected = [
        sum(combinations[i, j] * equations[j] for j in eachindex(equations))
        for i in 1:codimension
    ]
    affine = random_affine_slices(rng, variables, dimension)
    square_system = System(vcat(selected, affine); variables)
    result = HomotopyContinuation.solve(
        square_system; show_progress, threading,
    )

    accepted = Vector{Vector{ComplexF64}}()
    residuals = Float64[]
    for path in HomotopyContinuation.results(result)
        HomotopyContinuation.is_success(path) &&
            HomotopyContinuation.is_finite(path) &&
            HomotopyContinuation.is_nonsingular(path) ||
            continue
        solution_vector =
            ComplexF64.(HomotopyContinuation.solution(path))
        residual = maximum(
            abs.(ComplexF64.([
                HomotopyContinuation.evaluate(
                    equation,
                    variables => solution_vector,
                )
                for equation in equations
            ])),
        )
        if residual <= residual_tolerance
            push!(accepted, solution_vector)
            push!(residuals, residual)
        end
    end

    (;
        degree_candidate=length(accepted),
        accepted,
        maximum_residual=isempty(residuals) ? NaN : maximum(residuals),
        diagnostics=solution_diagnostics(result),
        result,
        square_system,
    )
end

"""
    solve_mu2_degree_ambient(n; ...)

Compute the degree of `μ₂(Λ_n)` from the minimal-polynomial matrix equations,
rather than from the factor parametrization.  It uses `codim` random equation
combinations and `dim` generic affine slices, then filters every solution by
all `n²` equations.
"""
function solve_mu2_degree_ambient(
    n::Integer;
    seed::Integer=1,
    residual_tolerance::Real=1.0e-7,
    show_progress::Bool=true,
    threading::Bool=true,
)
    N = ambient_dimension(n)
    variables = [Variable(Symbol("x", i)) for i in 1:N]
    equations = mu2_minimal_polynomial_residual(variables, n)
    solved = solve_ambient_equation_degree(
        equations,
        variables,
        table_dimension(n, 2);
        seed,
        residual_tolerance,
        show_progress,
        threading,
    )
    merge((; n, r=2, dimension=table_dimension(n, 2),
           codimension=N-table_dimension(n, 2)), solved)
end

"""
    solve_mu2_degree_monodromy(n; ...)

Compute the degree of the zero set of all `r=2` minimal-polynomial
equations directly as a witness set.  A generic product of two skew matrices
supplies one exact component point, a generic complementary affine subspace
through it supplies the initial slice, and monodromy enumerates its complete
fiber.  A successful trace test certifies numerical completeness of that
witness fiber.
"""
function solve_mu2_degree_monodromy(
    n::Integer;
    seed::Integer=1,
    timeout::Real=43_000.0,
    max_loops_no_progress::Integer=20,
    trace_test_tolerance::Real=1.0e-8,
    show_progress::Bool=true,
    threading::Bool=true,
)
    N = ambient_dimension(n)
    dimension = table_dimension(n, 2)
    variables = [Variable(Symbol("x", i)) for i in 1:N]
    equations = mu2_minimal_polynomial_residual(variables, n)
    system = System(equations; variables)

    point_rng = MersenneTwister(seed)
    parameters = sample_parameters_QQ(n, 2, point_rng)
    exact_point = parametrization(parameters, n, 2)
    start_point = ComplexF64.(Float64.(exact_point))

    # `rand_subspace` currently uses the default RNG.
    Random.seed!(UInt32(seed + 1))
    slice = HomotopyContinuation.rand_subspace(
        start_point; codim=dimension,
    )
    result = HomotopyContinuation.monodromy_solve(
        system,
        [start_point],
        slice;
        seed=UInt32(seed + 2),
        max_loops_no_progress,
        trace_test=true,
        trace_test_tol=trace_test_tolerance,
        timeout=Float64(timeout),
        show_progress,
        threading,
    )
    witness_points = HomotopyContinuation.solutions(result)
    residuals = [
        maximum(abs.(ComplexF64.([
            HomotopyContinuation.evaluate(
                equation,
                variables => point,
            )
            for equation in equations
        ])))
        for point in witness_points
    ]
    (;
        trace_complete=
            HomotopyContinuation.is_success(result) &&
            !isnothing(HomotopyContinuation.trace(result)),
        n,
        r=2,
        dimension,
        codimension=N - dimension,
        degree_candidate=HomotopyContinuation.nsolutions(result),
        trace=HomotopyContinuation.trace(result),
        success=HomotopyContinuation.is_success(result),
        returncode=result.returncode,
        tracked_loops=result.statistics.tracked_loops[],
        maximum_residual=isempty(residuals) ? NaN : maximum(residuals),
        seed,
        result,
        slice,
        start_point,
    )
end

"""
    solve_mu3_lambda4_degree_ambient(; ...)

Degree computation for `μ₃(Λ₄)` from its 15 quartics.  The square system has
three quartics and thirteen affine linear equations, hence only 64 paths.
"""
function solve_mu3_lambda4_degree_ambient(
;  seed::Integer=1,
    residual_tolerance::Real=1.0e-7,
    show_progress::Bool=true,
    threading::Bool=true,
)
    variables = [Variable(Symbol("x", i)) for i in 1:16]
    equations = mu3_lambda4_quartics(variables)
    solved = solve_ambient_equation_degree(
        equations,
        variables,
        table_dimension(4, 3);
        seed,
        residual_tolerance,
        show_progress,
        threading,
    )
    merge((; n=4, r=3, dimension=13, codimension=3), solved)
end
