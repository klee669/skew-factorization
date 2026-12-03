module SkewFactorizationImplicitization

using HomotopyContinuation
using LinearAlgebra
using Nemo
using Random

export ambient_dimension,
       parameter_count,
       skew_parameter_count,
       table_dimension,
       skew_matrix,
       factors_from_parameters,
       parametrization_matrix,
       parametrization,
       parametrization_jacobian,
       sample_parameters_QQ,
       generic_jacobian_rank,
       symmetry_lie_algebra,
       symmetry_basis_matrices,
       symmetry_constraints_float,
       symmetry_dimension_float,
       natural_continuous_generators,
       verify_natural_continuous_generators,
       degree_system,
       fiber_system,
       solve_degree_experiment,
       solution_diagnostics,
       solve_mu2_degree_ambient,
       solve_mu2_degree_monodromy,
       solve_mu3_lambda4_degree_ambient,
       homogeneous_exponents,
       total_monomials,
       interpolation_matrix_float,
       scan_degree_float,
       scan_degree_qr,
       candidate_cubic_span_dimension_QQ,
       mu2_cubic_component_check,
       candidate_quartic_span_dimension,
       scan_degree_torus_blocks,
       scan_cubic_ideal_degree_torus,
       scan_mu2_higher_degree_torus,
       scan_mu2_quartic_torus,
       candidate_cubic_span_dimension,
       scan_mu2_cubic_completeness,
       interpolation_kernel_QQ,
       polynomial_string,
       determinant3_equation,
       symmetric_determinant3_equation,
       verify_mu3_lambda3_equations,
       mu2_lambda4_quadrics,
       verify_mu2_lambda4_quadrics,
       characteristic_coefficients4,
       weighted_exponents,
       scan_conjugation_invariants,
       conjugation_invariant_kernel_QQ,
       invariant_polynomial_string,
       mu4_lambda4_equation,
       verify_mu4_lambda4_equation,
       symmetric_skew_coordinates,
       scan_symmetric_skew_bidegree,
       scan_symmetric_skew_degree,
       mu2_minimal_polynomial_residual,
       verify_mu2_minimal_polynomial,
       determinant_pencil_invariants6,
       mu3_lambda6_equation,
       verify_mu3_lambda6_equation,
       hodge_star4_skew,
       mu3_lambda4_quartics,
       verify_mu3_lambda4_quartics

include("parametrization.jl")
include("symmetry.jl")
include("degree.jl")
include("interpolation.jl")

end
