using SkewFactorizationImplicitization

degree_summary(s) = (; s.n, s.r, s.seed, count=s.degree_candidate, s.trace, trace_passed=s.trace_complete && s.trace < 1.0e-8, s.returncode, s.tracked_loops, s.maximum_residual)

# The slice is in matrix space, on the reduced Cayley–Hamilton equations.
degree32 = solve_mu2_degree_monodromy(3; seed=73, timeout=60.0, max_loops_no_progress=10, show_progress=false);
degree_summary(degree32)

# Palmetto: n=6 repeats.
degree62a = solve_mu2_degree_monodromy(6; seed=8601, timeout=43_000.0, max_loops_no_progress=25);
degree_summary(degree62a)
degree62b = solve_mu2_degree_monodromy(6; seed=9703, timeout=43_000.0, max_loops_no_progress=25);
degree_summary(degree62b)

# Palmetto: select a case. A timed-out run is a partial witness count.
degree_jobs = ((7, 17001), (7, 27011), (8, 18001), (9, 19001));
n, seed = degree_jobs[1];
large_degree = solve_mu2_degree_monodromy(n; seed, timeout=248_400.0, max_loops_no_progress=100, trace_test_tolerance=1.0e-8);
degree_summary(large_degree)
