skew_parameter_count(n::Integer) =
    n >= 2 ? n * (n - 1) ÷ 2 : throw(ArgumentError("n must be at least 2"))

parameter_count(n::Integer, r::Integer) =
    r >= 1 ? r * skew_parameter_count(n) :
    throw(ArgumentError("r must be positive"))

ambient_dimension(n::Integer) =
    n >= 2 ? n^2 : throw(ArgumentError("n must be at least 2"))

"""
    table_dimension(n, r)

Dimension of `μ_r(Λ_n)` from Table 1 of Ju--Kim, *Structured matrix
factorization length*.
"""
function table_dimension(n::Integer, r::Integer)
    n >= 2 || throw(ArgumentError("n must be at least 2"))
    r >= 1 || throw(ArgumentError("r must be positive"))

    n == 2 && return 1
    r == 1 && return skew_parameter_count(n)
    r == 2 && return n^2 - fld(3n, 2)

    n == 3 && return r == 3 ? 7 : 8
    if n == 4
        r == 3 && return 13
        r == 4 && return 15
        return 16
    end
    if n == 6
        r == 3 && return 35
        return 36
    end
    isodd(n) && n >= 5 && return n^2 - 1
    iseven(n) && n >= 8 && return n^2

    throw(ArgumentError("case (n,r)=($n,$r) is not covered by the table"))
end

function identity_matrix_like(x, n::Integer)
    M = fill(zero(x), n, n)
    for i in 1:n
        M[i, i] = one(x)
    end
    M
end

"""
    skew_matrix(p, n; offset=0)

Build an `n × n` skew-symmetric matrix from the consecutive upper-triangular
parameters in lexicographic order `(1,2),(1,3),…,(n-1,n)`.
"""
function skew_matrix(p::AbstractVector, n::Integer; offset::Integer=0)
    m = skew_parameter_count(n)
    0 <= offset && offset + m <= length(p) ||
        throw(ArgumentError("not enough parameters at offset $offset"))
    A = fill(zero(first(p)), n, n)
    k = offset
    for i in 1:n-1, j in i+1:n
        k += 1
        A[i, j] = p[k]
        A[j, i] = -p[k]
    end
    A
end

function factors_from_parameters(p::AbstractVector, n::Integer, r::Integer)
    length(p) == parameter_count(n, r) ||
        throw(ArgumentError("expected $(parameter_count(n,r)) parameters"))
    m = skew_parameter_count(n)
    [skew_matrix(p, n; offset=(k - 1) * m) for k in 1:r]
end

function parametrization_matrix(p::AbstractVector, n::Integer, r::Integer)
    factors = factors_from_parameters(p, n, r)
    X = identity_matrix_like(first(p), n)
    for A in factors
        X = X * A
    end
    X
end

"""Evaluate the skew-product parametrization in row-major ambient coordinates."""
function parametrization(p::AbstractVector, n::Integer, r::Integer)
    X = parametrization_matrix(p, n, r)
    [X[i, j] for i in 1:n for j in 1:n]
end

"""
    parametrization_jacobian(p, n, r)

Return the `n² × r*binomial(n,2)` Jacobian.  The column belonging to the
`(i,j)` parameter of factor `k` is
`A₁⋯Aₖ₋₁ (Eᵢⱼ-Eⱼᵢ) Aₖ₊₁⋯Aᵣ`.
"""
function parametrization_jacobian(p::AbstractVector, n::Integer, r::Integer)
    factors = factors_from_parameters(p, n, r)
    m = skew_parameter_count(n)
    s = parameter_count(n, r)
    z = zero(first(p))

    prefixes = Vector{typeof(factors[1])}(undef, r + 1)
    suffixes = Vector{typeof(factors[1])}(undef, r + 1)
    prefixes[1] = identity_matrix_like(first(p), n)
    for k in 1:r
        prefixes[k + 1] = prefixes[k] * factors[k]
    end
    suffixes[r + 1] = identity_matrix_like(first(p), n)
    for k in r:-1:1
        suffixes[k] = factors[k] * suffixes[k + 1]
    end

    J = fill(z, n^2, s)
    column = 0
    for k in 1:r, i in 1:n-1, j in i+1:n
        column += 1
        L, R = prefixes[k], suffixes[k + 1]
        for a in 1:n, b in 1:n
            J[(a - 1) * n + b, column] =
                L[a, i] * R[j, b] - L[a, j] * R[i, b]
        end
    end
    J
end

function sample_parameters_QQ(n::Integer, r::Integer, rng::AbstractRNG)
    choices = (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)
    QQFieldElem[QQ(rand(rng, choices)) for _ in 1:parameter_count(n, r)]
end

function nemo_matrix(A::AbstractMatrix)
    matrix(QQ, size(A, 1), size(A, 2),
           [QQ(A[i, j]) for i in axes(A, 1) for j in axes(A, 2)])
end

"""
    generic_jacobian_rank(n, r; seed=1, trials=8)

Maximum exact rational Jacobian rank among random integer samples.
"""
function generic_jacobian_rank(
    n::Integer,
    r::Integer;
    seed::Integer=1,
    trials::Integer=8,
)
    rng = MersenneTwister(seed)
    maximum(
        rank(nemo_matrix(parametrization_jacobian(
            sample_parameters_QQ(n, r, rng), n, r,
        )))
        for _ in 1:trials
    )
end
