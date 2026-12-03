total_monomials(nvariables::Integer, degree::Integer) =
    binomial(nvariables + degree - 1, degree)

"""
    homogeneous_exponents(nvariables, degree)

All exponent vectors of total degree `degree`, in lexicographic recursion
order.  Coordinates use `UInt16`, which is ample for the degrees considered
here while keeping interpolation metadata compact.
"""
function homogeneous_exponents(nvariables::Integer, degree::Integer)
    nvariables >= 1 || throw(ArgumentError("need at least one variable"))
    degree >= 0 || throw(ArgumentError("degree must be nonnegative"))
    result = Vector{Vector{UInt16}}()
    current = zeros(UInt16, nvariables)

    function visit(position, remaining)
        if position == nvariables
            current[position] = UInt16(remaining)
            push!(result, copy(current))
            return
        end
        for value in 0:remaining
            current[position] = UInt16(value)
            visit(position + 1, remaining - value)
        end
    end
    visit(1, degree)
    result
end

function coordinate_powers(q, degree)
    powers = Matrix{eltype(q)}(undef, length(q), degree + 1)
    powers[:, 1] .= one(first(q))
    for k in 1:degree
        powers[:, k + 1] .= powers[:, k] .* q
    end
    powers
end

function evaluate_monomials(q, exponents, degree)
    powers = coordinate_powers(q, degree)
    values = Vector{eltype(q)}(undef, length(exponents))
    for (column, exponent) in enumerate(exponents)
        value = one(first(q))
        for variable in eachindex(q)
            value *= powers[variable, Int(exponent[variable]) + 1]
        end
        values[column] = value
    end
    values
end

function monomial_supports(exponents)
    [
        [
            (variable, Int(exponent[variable]))
            for variable in eachindex(exponent)
            if !iszero(exponent[variable])
        ]
        for exponent in exponents
    ]
end

function evaluate_monomials_from_supports(q, supports, degree)
    powers = coordinate_powers(q, degree)
    [
        prod(powers[variable, exponent + 1]
             for (variable, exponent) in support)
        for support in supports
    ]
end

function normalized_float_sample(n, r, rng)
    p = randn(rng, parameter_count(n, r))
    q = parametrization(p, n, r)
    scale = norm(q)
    scale > eps(Float64) || return normalized_float_sample(n, r, rng)
    q ./ scale
end

function interpolation_matrix_float(
    n::Integer,
    r::Integer,
    degree::Integer;
    samples::Integer=total_monomials(ambient_dimension(n), degree) + 8,
    seed::Integer=1,
)
    N = ambient_dimension(n)
    exponents = homogeneous_exponents(N, degree)
    samples >= 1 || throw(ArgumentError("samples must be positive"))
    rng = MersenneTwister(seed)
    supports = monomial_supports(exponents)
    evaluation = Matrix{Float64}(undef, samples, length(exponents))
    for row in 1:samples
        q = normalized_float_sample(n, r, rng)
        evaluation[row, :] .= evaluate_monomials_from_supports(q, supports, degree)
    end
    evaluation, exponents
end

"""
    scan_degree_float(n, r, degree; ...)

Float64 homogeneous interpolation scan.  Singular values are scaled relative
to the largest one and both sides of the numerical rank gap are reported.
"""
function scan_degree_float(
    n::Integer,
    r::Integer,
    degree::Integer;
    samples::Integer=total_monomials(ambient_dimension(n), degree) + 8,
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    evaluation, exponents = interpolation_matrix_float(
        n, r, degree; samples, seed,
    )
    singular_values = svdvals(evaluation)
    scale = isempty(singular_values) ? 1.0 : first(singular_values)
    threshold = relative_tolerance * scale
    numerical_rank = count(>(threshold), singular_values)
    nullity = size(evaluation, 2) - numerical_rank
    smallest_nonzero_ratio = numerical_rank == 0 ?
        0.0 : singular_values[numerical_rank] / scale
    largest_zero_ratio = nullity == 0 || numerical_rank == length(singular_values) ?
        0.0 : singular_values[numerical_rank + 1] / scale
    (;
        n,
        r,
        degree,
        samples,
        columns=size(evaluation, 2),
        rank=numerical_rank,
        nullity,
        threshold,
        smallest_nonzero_ratio,
        largest_zero_ratio,
        singular_values,
        evaluation,
        exponents,
    )
end

"""
    scan_degree_qr(n, r, degree; ...)

Float64 homogeneous interpolation using column-pivoted QR.  This is the
large-case counterpart of `scan_degree_float`: it avoids a full SVD while
retaining the diagonal rank gap used to classify the kernel.
"""
function scan_degree_qr(
    n::Integer,
    r::Integer,
    degree::Integer;
    samples::Integer=total_monomials(ambient_dimension(n), degree) + 8,
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    evaluation, exponents = interpolation_matrix_float(
        n, r, degree; samples, seed,
    )
    factorization = qr(evaluation, ColumnNorm())
    diagonal = abs.(diag(factorization.R))
    scale = isempty(diagonal) ? 1.0 : maximum(diagonal)
    threshold = relative_tolerance * scale
    numerical_rank = count(>(threshold), diagonal)
    nullity = size(evaluation, 2) - numerical_rank
    ordered = sort(diagonal; rev=true)
    smallest_nonzero_ratio = numerical_rank == 0 ?
        0.0 : ordered[numerical_rank] / scale
    largest_zero_ratio = numerical_rank == length(ordered) ?
        0.0 : ordered[numerical_rank + 1] / scale
    (;
        n,
        r,
        degree,
        samples,
        columns=size(evaluation, 2),
        rank=numerical_rank,
        nullity,
        threshold,
        smallest_nonzero_ratio,
        largest_zero_ratio,
        diagonal,
    )
end

"""
    candidate_cubic_span_dimension_QQ(n; samples=n^2+8, seed=1)

Compute over `QQ` the rank of the entries of the `r=2` cubic
minimal-polynomial equation.  For `n=6`, the trace of the matrix equation
vanishes identically, giving the matching a priori upper bound `35`.
"""
function candidate_cubic_span_dimension_QQ(
    n::Integer;
    samples::Integer=n^2 + 8,
    seed::Integer=1,
)
    n in (5, 6) || throw(ArgumentError(
        "the r=2 minimal-polynomial equation is cubic only for n=5 or n=6"))
    rng = MersenneTwister(seed)
    evaluation = zero_matrix(QQ, samples, n^2)
    choices = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)
    for row in 1:samples
        q = QQFieldElem[QQ(rand(rng, choices)) for _ in 1:n^2]
        evaluation[row, :] = mu2_minimal_polynomial_residual(q, n)
    end
    exact_rank = rank(evaluation)
    upper_bound = n == 6 ? n^2 - 1 : n^2
    (;
        n,
        samples,
        candidates=n^2,
        exact_rank,
        upper_bound,
        span_dimension_certified=exact_rank == upper_bound,
    )
end

function cubic_polynomial_map_jacobian_QQ(map, q)
    q isa AbstractVector{QQFieldElem} ||
        throw(ArgumentError("q must be a vector over QQ"))
    base = map(q)
    rows, columns = length(base), length(q)
    J = zero_matrix(QQ, rows, columns)
    two = QQ(2)
    eight = QQ(8)
    twelve = QQ(12)
    for column in 1:columns
        qm2, qm1, qp1, qp2 = copy(q), copy(q), copy(q), copy(q)
        qm2[column] -= two
        qm1[column] -= one(QQ)
        qp1[column] += one(QQ)
        qp2[column] += two
        fm2, fm1, fp1, fp2 = map(qm2), map(qm1), map(qp1), map(qp2)
        for row in 1:rows
            # The five-point stencil is exact for every cubic polynomial.
            J[row, column] =
                (fm2[row] - eight * fm1[row] +
                 eight * fp1[row] - fp2[row]) / twelve
        end
    end
    J
end

"""
    mu2_cubic_component_check(n; seed=1)

At an exact rational image point, compute the Jacobian rank of all cubic
minimal-polynomial equations.  Equality with the Ju--Kim codimension proves
that `mu_2(Lambda_n)` is a generically reduced irreducible component of their
zero scheme.
"""
function mu2_cubic_component_check(n::Integer; seed::Integer=1)
    n in (5, 6) || throw(ArgumentError(
        "the r=2 minimal-polynomial equation is cubic only for n=5 or n=6"))
    rng = MersenneTwister(seed)
    parameters = sample_parameters_QQ(n, 2, rng)
    point = parametrization(parameters, n, 2)
    equations = mu2_minimal_polynomial_residual(point, n)
    all(iszero, equations) ||
        error("minimal-polynomial equations did not vanish at the image point")
    J = cubic_polynomial_map_jacobian_QQ(
        q -> mu2_minimal_polynomial_residual(q, n), point,
    )
    jacobian_rank = rank(J)
    dimension = table_dimension(n, 2)
    codimension = n^2 - dimension
    (;
        n,
        r=2,
        dimension,
        codimension,
        jacobian_rank,
        generically_reduced_component=jacobian_rank == codimension,
        point,
    )
end

"""
    candidate_quartic_span_dimension(n; ...)

Numerically compute `dim(I_3 R_1)` for the known cubic matrix equations.
Columns are the products of every matrix entry equation with every ambient
coordinate, evaluated at generic ambient matrices.
"""
function candidate_quartic_span_dimension(
    n::Integer;
    samples::Integer=n^4 + 8,
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    n in (5, 6) || throw(ArgumentError(
        "the r=2 minimal-polynomial equation is cubic only for n=5 or n=6"))
    rng = MersenneTwister(seed)
    candidates = n^4
    evaluation = Matrix{Float64}(undef, samples, candidates)
    for row in 1:samples
        q = randn(rng, n^2)
        equations = mu2_minimal_polynomial_residual(q, n)
        evaluation[row, :] .= vec(equations * transpose(q))
    end
    factorization = qr(evaluation, ColumnNorm())
    diagonal = sort(abs.(diag(factorization.R)); rev=true)
    scale = first(diagonal)
    rank_value = count(>(relative_tolerance * scale), diagonal)
    (;
        n,
        samples,
        candidates,
        span_dimension=rank_value,
        linear_syzygies=candidates - rank_value,
        smallest_nonzero_ratio=diagonal[rank_value] / scale,
        largest_zero_ratio=rank_value == length(diagonal) ?
            0.0 : diagonal[rank_value + 1] / scale,
    )
end

function conjugation_weight(exponent, n)
    weight = zeros(Int, n)
    for i in 1:n, j in 1:n
        multiplicity = Int(exponent[(i - 1) * n + j])
        weight[i] += multiplicity
        weight[j] -= multiplicity
    end
    Tuple(weight)
end

"""
    scan_degree_torus_blocks(n, r, degree; ...)

Split homogeneous interpolation into weight spaces for the diagonal
conjugation torus.  The variety is conjugation invariant, so its ideal is a
direct sum of these kernels.  This replaces one huge QR factorization by
small independent blocks.
"""
function scan_degree_torus_blocks(
    n::Integer,
    r::Integer,
    degree::Integer;
    seed::Integer=1,
    oversampling::Integer=8,
    relative_tolerance::Real=1.0e-10,
)
    exponents = homogeneous_exponents(ambient_dimension(n), degree)
    groups = Dict{Tuple,Vector{Int}}()
    for (column, exponent) in enumerate(exponents)
        weight = conjugation_weight(exponent, n)
        push!(get!(groups, weight, Int[]), column)
    end
    weights = sort!(collect(keys(groups)))
    rng = MersenneTwister(seed)
    records = NamedTuple[]
    for weight in weights
        columns = groups[weight]
        block_exponents = exponents[columns]
        supports = monomial_supports(block_exponents)
        sample_count = length(columns) + oversampling
        evaluation =
            Matrix{Float64}(undef, sample_count, length(columns))
        for row in 1:sample_count
            q = normalized_float_sample(n, r, rng)
            evaluation[row, :] .=
                evaluate_monomials_from_supports(q, supports, degree)
        end
        factorization = qr(evaluation, ColumnNorm())
        diagonal = sort(abs.(diag(factorization.R)); rev=true)
        scale = isempty(diagonal) ? 1.0 : first(diagonal)
        rank_value =
            count(>(relative_tolerance * scale), diagonal)
        nullity = length(columns) - rank_value
        push!(records, (;
            weight,
            columns=length(columns),
            rank=rank_value,
            nullity,
            smallest_nonzero_ratio=rank_value == 0 ?
                0.0 : diagonal[rank_value] / scale,
            largest_zero_ratio=nullity == 0 ?
                0.0 : diagonal[rank_value + 1] / scale,
        ))
    end
    positive = filter(record -> record.nullity > 0, records)
    (;
        n,
        r,
        degree,
        blocks=length(records),
        maximum_block_size=maximum(record.columns for record in records),
        columns=length(exponents),
        rank=sum(record.rank for record in records),
        nullity=sum(record.nullity for record in records),
        kernel_blocks=length(positive),
        minimum_nonzero_ratio=minimum(
            record.smallest_nonzero_ratio
            for record in records if record.rank > 0
        ),
        maximum_zero_ratio=isempty(positive) ? 0.0 :
            maximum(record.largest_zero_ratio for record in positive),
        positive,
        records,
    )
end

function add_weights(left::Tuple, right::Tuple)
    length(left) == length(right) ||
        throw(ArgumentError("weight lengths differ"))
    Tuple(left[k] + right[k] for k in eachindex(left))
end

"""
    scan_cubic_ideal_degree_torus(n, degree; ...)

Compute the degree-`degree` span of the ideal generated by the known cubic
matrix equation, blockwise under diagonal conjugation.  Candidate products
are evaluated at generic ambient matrices, so their numerical rank is their
coefficient-space span.
"""
function scan_cubic_ideal_degree_torus(
    n::Integer,
    degree::Integer;
    seed::Integer=1,
    oversampling::Integer=8,
    relative_tolerance::Real=1.0e-10,
)
    n in (5, 6) || throw(ArgumentError(
        "the r=2 minimal-polynomial equation is cubic only for n=5 or n=6"))
    degree >= 3 || throw(ArgumentError("degree must be at least 3"))
    multiplier_degree = degree - 3
    multiplier_exponents =
        homogeneous_exponents(ambient_dimension(n), multiplier_degree)
    multiplier_supports = monomial_supports(multiplier_exponents)
    multiplier_weights = [
        conjugation_weight(exponent, n)
        for exponent in multiplier_exponents
    ]

    equation_weights = Tuple[]
    for i in 1:n, j in 1:n
        weight = zeros(Int, n)
        weight[i] += 1
        weight[j] -= 1
        push!(equation_weights, Tuple(weight))
    end

    groups = Dict{Tuple,Vector{Tuple{Int,Int}}}()
    for equation in 1:n^2
        for monomial in eachindex(multiplier_exponents)
            weight = add_weights(
                equation_weights[equation],
                multiplier_weights[monomial],
            )
            push!(
                get!(groups, weight, Tuple{Int,Int}[]),
                (equation, monomial),
            )
        end
    end

    full_counts = Dict{Tuple,Int}()
    for exponent in homogeneous_exponents(ambient_dimension(n), degree)
        weight = conjugation_weight(exponent, n)
        full_counts[weight] = get(full_counts, weight, 0) + 1
    end

    rng = MersenneTwister(seed)
    records = NamedTuple[]
    for weight in sort!(collect(keys(groups)))
        candidates = groups[weight]
        coefficient_dimension = full_counts[weight]
        sample_count =
            min(length(candidates), coefficient_dimension) + oversampling
        evaluation =
            Matrix{Float64}(undef, sample_count, length(candidates))
        for row in 1:sample_count
            q = randn(rng, n^2)
            equations = mu2_minimal_polynomial_residual(q, n)
            powers = coordinate_powers(q, multiplier_degree)
            for (column, (equation, monomial)) in enumerate(candidates)
                value = equations[equation]
                for (variable, exponent) in multiplier_supports[monomial]
                    value *= powers[variable, exponent + 1]
                end
                evaluation[row, column] = value
            end
        end
        factorization = qr(evaluation, ColumnNorm())
        diagonal = sort(abs.(diag(factorization.R)); rev=true)
        scale = isempty(diagonal) ? 1.0 : first(diagonal)
        rank_value =
            count(>(relative_tolerance * scale), diagonal)
        push!(records, (;
            weight,
            candidates=length(candidates),
            coefficient_dimension,
            rank=rank_value,
            smallest_nonzero_ratio=rank_value == 0 ?
                0.0 : diagonal[rank_value] / scale,
            largest_zero_ratio=rank_value == length(diagonal) ?
                0.0 : diagonal[rank_value + 1] / scale,
        ))
    end
    (;
        n,
        degree,
        multiplier_degree,
        blocks=length(records),
        candidates=n^2 * length(multiplier_exponents),
        span_dimension=sum(record.rank for record in records),
        minimum_nonzero_ratio=minimum(
            record.smallest_nonzero_ratio
            for record in records if record.rank > 0
        ),
        maximum_zero_ratio=maximum(
            record.largest_zero_ratio for record in records
        ),
        records,
    )
end

function scan_mu2_higher_degree_torus(
    n::Integer,
    degree::Integer;
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    known = scan_cubic_ideal_degree_torus(
        n, degree; seed=seed + 10_000, relative_tolerance,
    )
    full = scan_degree_torus_blocks(
        n, 2, degree; seed, relative_tolerance,
    )
    (;
        n,
        r=2,
        degree,
        known,
        full,
        additional_nullity=full.nullity - known.span_dimension,
        generated_by_cubics_through_degree=
            full.nullity == known.span_dimension,
    )
end

"""
    scan_mu2_quartic_torus(n; ...)

Compare the full degree-four kernel, obtained blockwise under the diagonal
conjugation torus, with the quartics generated by the known cubics.
"""
function scan_mu2_quartic_torus(
    n::Integer;
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    known = candidate_quartic_span_dimension(
        n; seed=seed + 10_000, relative_tolerance,
    )
    full = scan_degree_torus_blocks(
        n, 2, 4; seed, relative_tolerance,
    )
    (;
        n,
        r=2,
        degree=4,
        known,
        full,
        additional_quartic_nullity=
            full.nullity - known.span_dimension,
        no_new_quartic_generators=
            full.nullity == known.span_dimension,
    )
end

"""
    candidate_cubic_span_dimension(n; ...)

Numerically compute the dimension of the span of the `n²` entries of the
exact `r=2` minimal-polynomial matrix equation.  Evaluation is at generic
ambient matrices, not at parametrized image points.
"""
function candidate_cubic_span_dimension(
    n::Integer;
    samples::Integer=n^2 + 8,
    seed::Integer=1,
    relative_tolerance::Real=1.0e-11,
)
    rng = MersenneTwister(seed)
    evaluation = Matrix{Float64}(undef, samples, n^2)
    for row in 1:samples
        q = randn(rng, n^2)
        evaluation[row, :] .= mu2_minimal_polynomial_residual(q, n)
    end
    factorization = qr(evaluation, ColumnNorm())
    diagonal = abs.(diag(factorization.R))
    scale = isempty(diagonal) ? 1.0 : maximum(diagonal)
    threshold = relative_tolerance * scale
    numerical_rank = count(>(threshold), diagonal)
    ordered = sort(diagonal; rev=true)
    smallest_nonzero_ratio = numerical_rank == 0 ?
        0.0 : ordered[numerical_rank] / scale
    largest_zero_ratio = numerical_rank == length(ordered) ?
        0.0 : ordered[numerical_rank + 1] / scale
    (;
        n,
        samples,
        candidates=n^2,
        span_dimension=numerical_rank,
        threshold,
        smallest_nonzero_ratio,
        largest_zero_ratio,
    )
end

function scan_mu2_cubic_completeness(
    n::Integer;
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    n in (5, 6) || throw(ArgumentError(
        "the r=2 minimal-polynomial equation is cubic only for n=5 or n=6"))
    records = [
        scan_degree_qr(
            n, 2, degree;
            seed=seed + degree,
            relative_tolerance,
        )
        for degree in 1:3
    ]
    candidate = candidate_cubic_span_dimension(
        n; seed=seed + 10_000,
    )
    cubic = records[3]
    (;
        n,
        r=2,
        records,
        candidate,
        cubic_kernel_complete=
            cubic.nullity == candidate.span_dimension,
    )
end

"""
    interpolation_kernel_QQ(n, r, degree; ...)

Exact rational interpolation, intended only after a Float64 scan has found a
small candidate kernel.  Returns a Nemo nullspace basis whose columns are
coefficient vectors in the matching exponent order.
"""
function interpolation_kernel_QQ(
    n::Integer,
    r::Integer,
    degree::Integer;
    samples::Integer=total_monomials(ambient_dimension(n), degree),
    seed::Integer=1,
)
    N = ambient_dimension(n)
    exponents = homogeneous_exponents(N, degree)
    rng = MersenneTwister(seed)
    evaluation = zero_matrix(QQ, samples, length(exponents))
    for row in 1:samples
        p = sample_parameters_QQ(n, r, rng)
        q = parametrization(p, n, r)
        values = evaluate_monomials(q, exponents, degree)
        for column in eachindex(values)
            evaluation[row, column] = values[column]
        end
    end
    nullity, basis = nullspace(evaluation)
    (; n, r, degree, samples, exponents, evaluation, nullity, basis)
end

function variable_name(n, index)
    i = fld(index - 1, n) + 1
    j = mod(index - 1, n) + 1
    "x$(i)$(j)"
end

function monomial_string(n, exponent)
    factors = String[]
    for (index, power) in enumerate(exponent)
        power == 0 && continue
        name = variable_name(n, index)
        push!(factors, power == 1 ? name : "$name^$power")
    end
    isempty(factors) ? "1" : join(factors, "*")
end

"""Format a column of an exact interpolation kernel as a polynomial."""
function polynomial_string(kernel, column::Integer)
    1 <= column <= kernel.nullity || throw(BoundsError())
    coefficients = [
        kernel.basis[row, column] for row in 1:nrows(kernel.basis)
    ]
    denominator_lcm = foldl(
        lcm, (denominator(c) for c in coefficients); init=ZZ(1),
    )
    integers = [ZZ(c * denominator_lcm) for c in coefficients]
    divisor = foldl(gcd, abs.(integers); init=ZZ(0))
    !iszero(divisor) && (integers = divexact.(integers, divisor))
    first_nonzero = findfirst(!iszero, integers)
    first_nonzero !== nothing && integers[first_nonzero] < 0 &&
        (integers = -integers)

    terms = String[]
    for (coefficient, exponent) in zip(integers, kernel.exponents)
        iszero(coefficient) && continue
        magnitude = abs(coefficient)
        monomial = monomial_string(kernel.n, exponent)
        body = magnitude == 1 ? monomial : "$magnitude*$monomial"
        if isempty(terms)
            push!(terms, coefficient < 0 ? "-$body" : body)
        else
            push!(terms, coefficient < 0 ? " - $body" : " + $body")
        end
    end
    isempty(terms) ? "0" : join(terms)
end

function determinant3_entries(q)
    length(q) == 9 || throw(ArgumentError("expected 9 row-major entries"))
    q[1] * q[5] * q[9] + q[2] * q[6] * q[7] + q[3] * q[4] * q[8] -
    q[3] * q[5] * q[7] - q[2] * q[4] * q[9] - q[1] * q[6] * q[8]
end

"""The cubic `det(X)` on row-major coordinates of a `3 × 3` matrix."""
determinant3_equation(q) = determinant3_entries(q)

"""
The cubic `det(X+Xᵀ)` on row-major coordinates of a `3 × 3` matrix.

For `X=ABC` with three `3 × 3` skew-symmetric factors this vanishes because,
writing the factors as cross-product matrices,

`X+Xᵀ = b(a×c)ᵀ + (a×c)bᵀ`,

which has rank at most two.
"""
function symmetric_determinant3_equation(q)
    S = [
        q[(i - 1) * 3 + j] + q[(j - 1) * 3 + i]
        for i in 1:3 for j in 1:3
    ]
    determinant3_entries(S)
end

function verify_mu3_lambda3_equations(; seed::Integer=1, trials::Integer=20)
    rng = MersenneTwister(seed)
    for _ in 1:trials
        p = sample_parameters_QQ(3, 3, rng)
        q = parametrization(p, 3, 3)
        iszero(determinant3_equation(q)) || return false
        iszero(symmetric_determinant3_equation(q)) || return false
    end
    true
end

"""
    mu2_lambda4_quadrics(q)

Return the 15 independent entries of

`Y² - tr(Y²)/4 I`, where `Y=X-tr(X)/4 I`.

They vanish on `μ₂(Λ₄)`.  Indeed, a generic product of two invertible
skew-symmetric matrices is self-adjoint for a symplectic form.  Its generic
eigenspaces are therefore even-dimensional, so in dimension four it has two
eigenvalues of multiplicity two and satisfies a quadratic polynomial.  The
identity extends to the image closure.
"""
function mu2_lambda4_quadrics(q)
    length(q) == 16 || throw(ArgumentError("expected 16 row-major entries"))
    X = [q[(i - 1) * 4 + j] for i in 1:4, j in 1:4]
    quarter = one(first(q)) / 4
    trace_X = sum(X[i, i] for i in 1:4)
    Y = copy(X)
    for i in 1:4
        Y[i, i] -= quarter * trace_X
    end
    Y2 = Y * Y
    scalar = quarter * sum(Y2[i, i] for i in 1:4)

    equations = eltype(q)[]
    # Twelve off-diagonal entries.
    for i in 1:4, j in 1:4
        i == j || push!(equations, Y2[i, j])
    end
    # Three independent diagonal differences.
    for i in 2:4
        push!(equations, Y2[i, i] - scalar)
    end
    equations
end

function verify_mu2_lambda4_quadrics(; seed::Integer=1, trials::Integer=20)
    rng = MersenneTwister(seed)
    for _ in 1:trials
        p = sample_parameters_QQ(4, 2, rng)
        q = parametrization(p, 4, 2)
        all(iszero, mu2_lambda4_quadrics(q)) || return false
    end
    true
end

"""
    characteristic_coefficients4(q)

Return `(e₁,e₂,e₃,e₄)` for a row-major `4 × 4` matrix, where
`det(tI-X)=t⁴-e₁t³+e₂t²-e₃t+e₄`.  Their polynomial weights are `1,2,3,4`.
"""
function characteristic_coefficients4(q)
    length(q) == 16 || throw(ArgumentError("expected 16 row-major entries"))
    X = [q[(i - 1) * 4 + j] for i in 1:4, j in 1:4]
    p1 = sum(X[i, i] for i in 1:4)
    X2 = X * X
    p2 = sum(X2[i, i] for i in 1:4)
    X3 = X2 * X
    p3 = sum(X3[i, i] for i in 1:4)
    two = one(first(q)) + one(first(q))
    three = two + one(first(q))
    six = two * three
    e1 = p1
    e2 = (p1^2 - p2) / two
    e3 = (p1^3 - three * p1 * p2 + two * p3) / six
    e4 = determinant4_entries(X)
    [e1, e2, e3, e4]
end

function determinant4_entries(X)
    value = zero(X[1, 1])
    for permutation in (
        (1,2,3,4), (1,2,4,3), (1,3,2,4), (1,3,4,2),
        (1,4,2,3), (1,4,3,2), (2,1,3,4), (2,1,4,3),
        (2,3,1,4), (2,3,4,1), (2,4,1,3), (2,4,3,1),
        (3,1,2,4), (3,1,4,2), (3,2,1,4), (3,2,4,1),
        (3,4,1,2), (3,4,2,1), (4,1,2,3), (4,1,3,2),
        (4,2,1,3), (4,2,3,1), (4,3,1,2), (4,3,2,1),
    )
        inversions = sum(
            permutation[i] > permutation[j]
            for i in 1:3 for j in i+1:4
        )
        term = prod(X[i, permutation[i]] for i in 1:4)
        value += iseven(inversions) ? term : -term
    end
    value
end

function weighted_exponents(weights::AbstractVector{<:Integer}, degree::Integer)
    degree >= 0 || throw(ArgumentError("degree must be nonnegative"))
    result = Vector{Vector{UInt16}}()
    current = zeros(UInt16, length(weights))

    function visit(position, remaining)
        if position == length(weights)
            remaining % weights[position] == 0 || return
            current[position] = UInt16(remaining ÷ weights[position])
            push!(result, copy(current))
            return
        end
        for exponent in 0:fld(remaining, weights[position])
            current[position] = UInt16(exponent)
            visit(position + 1, remaining - exponent * weights[position])
        end
    end
    visit(1, degree)
    result
end

function evaluate_invariant_monomials(invariants, exponents)
    [
        prod(invariants[i]^Int(exponent[i]) for i in eachindex(invariants))
        for exponent in exponents
    ]
end

"""
    scan_conjugation_invariants(n, r, weighted_degree; ...)

For even `r`, scan only the conjugation-invariant subring.  For `n=4` this is
the polynomial ring in the characteristic coefficients of weights `1:4`,
often reducing thousands or millions of ambient monomials to a few dozen.
"""
function scan_conjugation_invariants(
    n::Integer,
    r::Integer,
    weighted_degree::Integer;
    samples::Integer=length(weighted_exponents(1:4, weighted_degree)) + 8,
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    n == 4 || throw(ArgumentError("currently implemented for n=4"))
    iseven(r) || throw(ArgumentError("conjugation action requires even r"))
    exponents = weighted_exponents(1:4, weighted_degree)
    rng = MersenneTwister(seed)
    evaluation = Matrix{Float64}(undef, samples, length(exponents))
    for row in 1:samples
        q = normalized_float_sample(n, r, rng)
        invariants = characteristic_coefficients4(q)
        evaluation[row, :] .=
            evaluate_invariant_monomials(invariants, exponents)
    end
    singular_values = svdvals(evaluation)
    scale = isempty(singular_values) ? 1.0 : first(singular_values)
    numerical_rank = count(>(relative_tolerance * scale), singular_values)
    nullity = size(evaluation, 2) - numerical_rank
    smallest_nonzero_ratio = numerical_rank == 0 ?
        0.0 : singular_values[numerical_rank] / scale
    largest_zero_ratio = nullity == 0 || numerical_rank == length(singular_values) ?
        0.0 : singular_values[numerical_rank + 1] / scale
    (; n, r, weighted_degree, samples, exponents, evaluation,
       columns=size(evaluation, 2), rank=numerical_rank, nullity,
       smallest_nonzero_ratio, largest_zero_ratio, singular_values)
end

function conjugation_invariant_kernel_QQ(
    n::Integer,
    r::Integer,
    weighted_degree::Integer;
    samples::Integer=length(weighted_exponents(1:4, weighted_degree)) + 4,
    seed::Integer=1,
)
    n == 4 || throw(ArgumentError("currently implemented for n=4"))
    iseven(r) || throw(ArgumentError("conjugation action requires even r"))
    exponents = weighted_exponents(1:4, weighted_degree)
    rng = MersenneTwister(seed)
    evaluation = zero_matrix(QQ, samples, length(exponents))
    for row in 1:samples
        p = sample_parameters_QQ(n, r, rng)
        invariants = characteristic_coefficients4(parametrization(p, n, r))
        values = evaluate_invariant_monomials(invariants, exponents)
        for column in eachindex(values)
            evaluation[row, column] = values[column]
        end
    end
    nullity, basis = nullspace(evaluation)
    (; n, r, weighted_degree, samples, exponents, evaluation, nullity, basis)
end

function invariant_polynomial_string(kernel, column::Integer)
    coefficients = [
        kernel.basis[row, column] for row in 1:nrows(kernel.basis)
    ]
    denominator_lcm = foldl(
        lcm, (denominator(c) for c in coefficients); init=ZZ(1),
    )
    integers = [ZZ(c * denominator_lcm) for c in coefficients]
    divisor = foldl(gcd, abs.(integers); init=ZZ(0))
    !iszero(divisor) && (integers = divexact.(integers, divisor))
    first_nonzero = findfirst(!iszero, integers)
    first_nonzero !== nothing && integers[first_nonzero] < 0 &&
        (integers = -integers)

    terms = String[]
    for (coefficient, exponent) in zip(integers, kernel.exponents)
        iszero(coefficient) && continue
        factors = String[]
        for i in 1:4
            exponent[i] == 0 && continue
            push!(factors, exponent[i] == 1 ? "e$i" : "e$i^$(exponent[i])")
        end
        monomial = isempty(factors) ? "1" : join(factors, "*")
        magnitude = abs(coefficient)
        body = magnitude == 1 ? monomial : "$magnitude*$monomial"
        if isempty(terms)
            push!(terms, coefficient < 0 ? "-$body" : body)
        else
            push!(terms, coefficient < 0 ? " - $body" : " + $body")
        end
    end
    isempty(terms) ? "0" : join(terms)
end

"""
The degree-six equation of `μ₄(Λ₄)`:

`e₃(X)² - e₁(X)² e₄(X)`.
"""
function mu4_lambda4_equation(q)
    e1, _, e3, e4 = characteristic_coefficients4(q)
    e3^2 - e1^2 * e4
end

function verify_mu4_lambda4_equation(; seed::Integer=1, trials::Integer=20)
    rng = MersenneTwister(seed)
    for _ in 1:trials
        p = sample_parameters_QQ(4, 4, rng)
        q = parametrization(p, 4, 4)
        iszero(mu4_lambda4_equation(q)) || return false
    end
    true
end

"""
    symmetric_skew_coordinates(q, n)

Coordinates on `Sym²(Cⁿ) ⊕ Λ²(Cⁿ)` obtained from `X+Xᵀ` and `X-Xᵀ`.
Diagonal symmetric coordinates are taken as `xᵢᵢ`; rescaling them by two
would define the same bidegree decomposition.
"""
function symmetric_skew_coordinates(q, n::Integer)
    length(q) == n^2 || throw(ArgumentError("expected $(n^2) entries"))
    index(i, j) = (i - 1) * n + j
    symmetric = eltype(q)[]
    skew = eltype(q)[]
    for i in 1:n
        push!(symmetric, q[index(i, i)])
        for j in i+1:n
            push!(symmetric, q[index(i, j)] + q[index(j, i)])
            push!(skew, q[index(i, j)] - q[index(j, i)])
        end
    end
    symmetric, skew
end

function bidegree_exponents(nsymmetric, nskew, symmetric_degree, skew_degree)
    symmetric_exponents =
        homogeneous_exponents(nsymmetric, symmetric_degree)
    skew_exponents = homogeneous_exponents(nskew, skew_degree)
    [
        (symmetric=symmetric_exponent, skew=skew_exponent)
        for symmetric_exponent in symmetric_exponents
        for skew_exponent in skew_exponents
    ]
end

function evaluate_bidegree_monomials(symmetric, skew, exponents)
    symmetric_degree = isempty(exponents) ? 0 :
        sum(Int, first(exponents).symmetric)
    skew_degree = isempty(exponents) ? 0 :
        sum(Int, first(exponents).skew)
    symmetric_powers = coordinate_powers(symmetric, symmetric_degree)
    skew_powers = coordinate_powers(skew, skew_degree)

    values = Vector{eltype(symmetric)}(undef, length(exponents))
    for (column, exponent_pair) in enumerate(exponents)
        value = one(first(symmetric))
        for i in eachindex(symmetric)
            value *= symmetric_powers[
                i, Int(exponent_pair.symmetric[i]) + 1,
            ]
        end
        for i in eachindex(skew)
            value *= skew_powers[i, Int(exponent_pair.skew[i]) + 1]
        end
        values[column] = value
    end
    values
end

"""
    scan_symmetric_skew_bidegree(n, r, a, b; ...)

Float64 interpolation in the `(deg(X+Xᵀ),deg(X-Xᵀ))=(a,b)` block.  For
`(n,r)=(4,3)`, transpose is the additional infinitesimal symmetry found by
the Biaggi computation, so every homogeneous ideal piece splits this way.
"""
function scan_symmetric_skew_bidegree(
    n::Integer,
    r::Integer,
    symmetric_degree::Integer,
    skew_degree::Integer;
    samples::Integer=0,
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    nsymmetric = n * (n + 1) ÷ 2
    nskew = n * (n - 1) ÷ 2
    exponents = bidegree_exponents(
        nsymmetric, nskew, symmetric_degree, skew_degree,
    )
    samples = samples == 0 ? length(exponents) + 8 : samples
    rng = MersenneTwister(seed)
    evaluation = Matrix{Float64}(undef, samples, length(exponents))
    for row in 1:samples
        q = normalized_float_sample(n, r, rng)
        symmetric, skew = symmetric_skew_coordinates(q, n)
        evaluation[row, :] .=
            evaluate_bidegree_monomials(symmetric, skew, exponents)
    end
    singular_values = svdvals(evaluation)
    scale = isempty(singular_values) ? 1.0 : first(singular_values)
    numerical_rank = count(>(relative_tolerance * scale), singular_values)
    nullity = size(evaluation, 2) - numerical_rank
    smallest_nonzero_ratio = numerical_rank == 0 ?
        0.0 : singular_values[numerical_rank] / scale
    largest_zero_ratio = nullity == 0 || numerical_rank == length(singular_values) ?
        0.0 : singular_values[numerical_rank + 1] / scale
    (; n, r, symmetric_degree, skew_degree, samples, columns=length(exponents),
       exponents, evaluation, singular_values, rank=numerical_rank, nullity,
       smallest_nonzero_ratio, largest_zero_ratio)
end

function scan_symmetric_skew_degree(
    n::Integer,
    r::Integer,
    degree::Integer;
    seed::Integer=1,
    relative_tolerance::Real=1.0e-10,
)
    [
        scan_symmetric_skew_bidegree(
            n, r, a, degree - a;
            seed=seed + 1009a,
            relative_tolerance,
        )
        for a in 0:degree
    ]
end

"""
    mu2_minimal_polynomial_residual(q, n)

Return the entries of the generic minimal-polynomial equation for
`μ₂(Λ_n)`.

For `n=2m`, a generic product has `m` eigenvalues, each with multiplicity
two.  For `n=2m+1`, it additionally has a simple zero eigenvalue.  Newton
identities recover the elementary symmetric functions of the distinct
nonzero eigenvalues from

`p_k = tr(X^k)/2`.

The resulting matrix polynomial has degree `m` for even `n` and `m+1` for
odd `n`.
"""
function mu2_minimal_polynomial_residual(q, n::Integer)
    length(q) == n^2 || throw(ArgumentError("expected $(n^2) entries"))
    X = [q[(i - 1) * n + j] for i in 1:n, j in 1:n]
    m = fld(n, 2)
    one_q = one(first(q))
    two = one_q + one_q

    extra_x = isodd(n) ? 1 : 0
    powers = Any[identity_matrix_like(first(q), n)]
    for k in 1:m+extra_x
        push!(powers, powers[end] * X)
    end
    power_sums = [
        sum(powers[k + 1][i, i] for i in 1:n) / two
        for k in 1:m
    ]

    elementary = fill(zero(first(q)), m + 1)
    elementary[1] = one_q
    for k in 1:m
        numerator = zero(first(q))
        for i in 1:k
            sign = isodd(i - 1) ? -one_q : one_q
            numerator +=
                sign * elementary[k - i + 1] * power_sums[i]
        end
        elementary[k + 1] = numerator / k
    end

    result = fill(zero(first(q)), n, n)
    for k in 0:m
        sign = isodd(k) ? -one_q : one_q
        exponent = m - k + extra_x
        result .+= sign * elementary[k + 1] .* powers[exponent + 1]
    end
    [result[i, j] for i in 1:n for j in 1:n]
end

function verify_mu2_minimal_polynomial(
    n::Integer;
    seed::Integer=1,
    trials::Integer=20,
)
    rng = MersenneTwister(seed)
    for _ in 1:trials
        p = sample_parameters_QQ(n, 2, rng)
        q = parametrization(p, n, 2)
        all(iszero, mu2_minimal_polynomial_residual(q, n)) || return false
    end
    true
end

"""
    determinant_pencil_invariants6(q)

For a `6 × 6` matrix put `S=X+Xᵀ`, `K=X-Xᵀ` and return
`(c₀,c₂,c₄,c₆)` from

`det(S+tK)=c₀+c₂t²+c₄t⁴+c₆t⁶`.

The implementation is exact over `QQ`; the four coefficients are recovered
from the values at `t=0,1,2,3`.
"""
function determinant_pencil_invariants6(q::AbstractVector{QQFieldElem})
    length(q) == 36 || throw(ArgumentError("expected 36 row-major entries"))
    X = matrix(QQ, 6, 6, collect(q))
    S = X + transpose(X)
    K = X - transpose(X)
    values = matrix(
        QQ, 4, 1,
        [det(S + QQ(t) * K) for t in 0:3],
    )
    vandermonde = matrix(
        QQ, 4, 4,
        [QQ(t)^(2k) for t in 0:3 for k in 0:3],
    )
    coefficients = inv(vandermonde) * values
    [coefficients[i, 1] for i in 1:4]
end

"""
The degree-twelve hypersurface equation of `μ₃(Λ₆)`.

If `(c₀,c₂,c₄,c₆)` are the determinant-pencil invariants, it is

`c₄² - 4c₂c₆ - 8c₀c₆ - 2c₀c₄ + c₀²`.
"""
function mu3_lambda6_equation(q::AbstractVector{QQFieldElem})
    c0, c2, c4, c6 = determinant_pencil_invariants6(q)
    c4^2 - 4c2*c6 - 8c0*c6 - 2c0*c4 + c0^2
end

function verify_mu3_lambda6_equation(; seed::Integer=1, trials::Integer=20)
    rng = MersenneTwister(seed)
    for _ in 1:trials
        p = sample_parameters_QQ(6, 3, rng)
        q = parametrization(p, 6, 3)
        iszero(mu3_lambda6_equation(q)) || return false
    end
    true
end

"""Hodge star of a `4 × 4` skew-symmetric matrix in the standard orientation."""
function hodge_star4_skew(K)
    size(K) == (4, 4) || throw(ArgumentError("expected a 4 × 4 matrix"))
    H = fill(zero(K[1, 1]), 4, 4)
    entries = (
        (1, 2,  K[3, 4]),
        (1, 3, -K[2, 4]),
        (1, 4,  K[2, 3]),
        (2, 3,  K[1, 4]),
        (2, 4, -K[1, 3]),
        (3, 4,  K[1, 2]),
    )
    for (i, j, value) in entries
        H[i, j] = value
        H[j, i] = -value
    end
    H
end

"""
    mu3_lambda4_quartics(q)

The 15 bidegree-`(2,2)` quartics for `μ₃(Λ₄)`.

Put `S=X+Xᵀ`, `K=X-Xᵀ`, and `Z=S⋆K`.  The equations state that the
traceless part of `Z` has scalar square, exactly as in the quadratic
minimal-polynomial equations for `μ₂(Λ₄)`.
"""
function mu3_lambda4_quartics(q)
    length(q) == 16 || throw(ArgumentError("expected 16 row-major entries"))
    X = [q[(i - 1) * 4 + j] for i in 1:4, j in 1:4]
    S = X + transpose(X)
    K = X - transpose(X)
    Z = S * hodge_star4_skew(K)
    z = [Z[i, j] for i in 1:4 for j in 1:4]
    mu2_lambda4_quadrics(z)
end

function verify_mu3_lambda4_quartics(; seed::Integer=1, trials::Integer=20)
    rng = MersenneTwister(seed)
    for _ in 1:trials
        p = sample_parameters_QQ(4, 3, rng)
        q = parametrization(p, 4, 3)
        all(iszero, mu3_lambda4_quartics(q)) || return false
    end
    true
end
