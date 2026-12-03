function sample_constraints(p::AbstractVector, n::Integer, r::Integer)
    N = ambient_dimension(n)
    q = parametrization(p, n, r)
    J = nemo_matrix(parametrization_jacobian(p, n, r))
    jacobian_rank = rank(J)
    normal_dimension, normals = nullspace(transpose(J))
    constraints = zero_matrix(QQ, normal_dimension, N^2)

    for ell in 1:normal_dimension, i in 1:N, j in 1:N
        constraints[ell, (i - 1) * N + j] =
            normals[i, ell] * q[j]
    end
    jacobian_rank, constraints
end

"""
    symmetry_lie_algebra(n, r; ...)

Exact-rational implementation of Algorithm 1 of Biaggi--Draisma--Gesmundo--
Maraj--Mišinová.  It returns the Lie algebra of ambient linear maps preserving
the image closure of the skew-product parametrization.

This exact implementation is intended for the small cases.  Larger cases use
the same constraints with modular or numerical rank calculations.
"""
function symmetry_lie_algebra(
    n::Integer,
    r::Integer;
    seed::Integer=1,
    rank_trials::Integer=12,
    stable_rounds::Integer=6,
    max_samples::Integer=256,
    verbose::Bool=true,
)
    N = ambient_dimension(n)
    unknowns = N^2
    rng = MersenneTwister(seed)
    generic_rank = generic_jacobian_rank(
        n, r; seed=seed + 10_000, trials=rank_trials,
    )
    constraints = zero_matrix(QQ, 0, unknowns)
    previous_dimension = unknowns
    stable = 0
    accepted_samples = 0
    basis = identity_matrix(QQ, unknowns)

    while accepted_samples < max_samples && stable < stable_rounds
        p = sample_parameters_QQ(n, r, rng)
        sample_rank, new_constraints = sample_constraints(p, n, r)
        sample_rank == generic_rank || continue

        constraints = vcat(constraints, new_constraints)
        dimension, basis = nullspace(constraints)
        accepted_samples += 1

        if dimension == previous_dimension
            stable += 1
        else
            previous_dimension = dimension
            stable = 0
        end
        verbose && println(
            "sample=$accepted_samples jacobian_rank=$sample_rank ",
            "symmetry_upper_bound=$dimension stable=$stable",
        )
    end

    (; n, r, generic_rank, accepted_samples, stable, constraints, basis)
end

function symmetry_basis_matrices(result)
    N = ambient_dimension(result.n)
    [
        matrix(
            QQ, N, N,
            [result.basis[i, col] for i in 1:N^2],
        )
        for col in 1:ncols(result.basis)
    ]
end

coordinate_index(n, i, j) = (i - 1) * n + j

function ambient_identity(n::Integer)
    identity_matrix(QQ, ambient_dimension(n))
end

"""
    natural_continuous_generators(n, r)

Return the evident infinitesimal action on `Mat_n`:

- even `r`: conjugation `X ↦ gXg⁻¹`, together with ambient scaling;
- odd `r`: congruence `X ↦ gXgᵀ` (which already contains scaling).

The returned matrix has one row-major vectorized ambient operator per column.
"""
function natural_continuous_generators(n::Integer, r::Integer)
    N = ambient_dimension(n)
    operators = typeof(zero_matrix(QQ, N, N))[]

    for a in 1:n, b in 1:n
        # For even r the scalar H acts trivially.  Omit one diagonal matrix
        # and add ambient scaling separately.
        iseven(r) && a == n && b == n && continue
        A = zero_matrix(QQ, N, N)
        for i in 1:n, j in 1:n
            source = coordinate_index(n, i, j)
            if iseven(r)
                # H*X - X*H
                i == a && (A[coordinate_index(n, b, j), source] += 1)
                j == b && (A[coordinate_index(n, i, a), source] -= 1)
            else
                # H*X + X*H^T
                i == a && (A[coordinate_index(n, b, j), source] += 1)
                j == a && (A[coordinate_index(n, i, b), source] += 1)
            end
        end
        push!(operators, A)
    end

    iseven(r) && push!(operators, ambient_identity(n))
    columns = [
        A[i, j] for i in 1:N for j in 1:N
        for A in operators
    ]
    # The comprehension above groups entries before operators in Julia, so
    # build columns explicitly to make the representation unambiguous.
    M = zero_matrix(QQ, N^2, length(operators))
    for (col, A) in enumerate(operators), i in 1:N, j in 1:N
        M[(i - 1) * N + j, col] = A[i, j]
    end
    M
end

function verify_natural_continuous_generators(result)
    generators = natural_continuous_generators(result.n, result.r)
    annihilated = is_zero(result.constraints * generators)
    contained =
        rank(hcat(result.basis, generators)) == rank(result.basis)
    same_space =
        contained &&
        ncols(result.basis) == rank(generators)
    (; annihilated, contained, same_space,
       computed_dimension=ncols(result.basis),
       natural_dimension=rank(generators))
end

"""
    symmetry_constraints_float(n, r; ...)

Assemble the Biaggi tangent-normal constraints in Float64 without repeatedly
recomputing an exact nullspace.  At each generic sample the normal space is
taken from the left singular vectors of the parametrization Jacobian.
"""
function symmetry_constraints_float(
    n::Integer,
    r::Integer;
    samples::Integer=0,
    oversampling::Integer=16,
    seed::Integer=1,
    verbose_every::Integer=100,
)
    N = ambient_dimension(n)
    d = table_dimension(n, r)
    codimension = N - d
    codimension > 0 || return (;
        constraints=zeros(Float64, 0, N^2), samples=0, n, r,
        dimension=d, codimension, unknowns=N^2,
    )
    natural_upper_bound = n^2
    samples = samples == 0 ?
        cld(N^2 - natural_upper_bound + oversampling, codimension) :
        samples
    rng = MersenneTwister(seed)
    constraints = Matrix{Float64}(undef, samples * codimension, N^2)

    for sample in 1:samples
        p = randn(rng, parameter_count(n, r))
        q = parametrization(p, n, r)
        q ./= norm(q)
        J = parametrization_jacobian(p, n, r)
        decomposition = svd(J; full=true)
        scale = first(decomposition.S)
        numerical_rank = count(>(1.0e-11 * scale), decomposition.S)
        numerical_rank == d || error(
            "nongeneric numerical Jacobian rank $numerical_rank, expected $d",
        )
        normals = decomposition.U[:, d+1:N]

        first_row = (sample - 1) * codimension + 1
        for ell in 1:codimension
            row = first_row + ell - 1
            for i in 1:N, j in 1:N
                constraints[row, (i - 1) * N + j] =
                    normals[i, ell] * q[j]
            end
        end
        verbose_every > 0 && sample % verbose_every == 0 &&
            println("assembled_samples=$sample rows=$(sample*codimension)")
    end
    (; constraints, samples, n, r, dimension=d, codimension, unknowns=N^2)
end

"""
    symmetry_dimension_float(n, r; method=:qr, ...)

Numerically rank the accumulated Biaggi constraints.  Pivoted QR is the fast
default for large Palmetto jobs.  `method=:svd` is slower but provides a more
direct singular-value gap diagnostic.
"""
function symmetry_dimension_float(
    n::Integer,
    r::Integer;
    method::Symbol=:qr,
    relative_tolerance::Real=1.0e-10,
    kwargs...,
)
    data = symmetry_constraints_float(n, r; kwargs...)
    C = data.constraints
    if isempty(C)
        return merge(data, (;
            method, rank=0, symmetry_dimension=data.unknowns,
            threshold=0.0, smallest_nonzero_ratio=Inf,
            largest_zero_ratio=0.0,
        ))
    end

    if method == :qr
        factorization = qr(C, ColumnNorm())
        diagonal = abs.(diag(factorization.R))
        scale = isempty(diagonal) ? 1.0 : first(diagonal)
        threshold = relative_tolerance * scale
        numerical_rank = count(>(threshold), diagonal)
        smallest_nonzero_ratio = numerical_rank == 0 ?
            0.0 : diagonal[numerical_rank] / scale
        largest_zero_ratio = numerical_rank == length(diagonal) ?
            0.0 : diagonal[numerical_rank + 1] / scale
        return merge(data, (;
            method,
            rank=numerical_rank,
            symmetry_dimension=data.unknowns - numerical_rank,
            threshold,
            smallest_nonzero_ratio,
            largest_zero_ratio,
            diagonal,
        ))
    elseif method == :svd
        singular_values = svdvals(C)
        scale = isempty(singular_values) ? 1.0 : first(singular_values)
        threshold = relative_tolerance * scale
        numerical_rank = count(>(threshold), singular_values)
        smallest_nonzero_ratio = numerical_rank == 0 ?
            0.0 : singular_values[numerical_rank] / scale
        largest_zero_ratio = numerical_rank == length(singular_values) ?
            0.0 : singular_values[numerical_rank + 1] / scale
        return merge(data, (;
            method,
            rank=numerical_rank,
            symmetry_dimension=data.unknowns - numerical_rank,
            threshold,
            smallest_nonzero_ratio,
            largest_zero_ratio,
            singular_values,
        ))
    end
    throw(ArgumentError("method must be :qr or :svd"))
end
