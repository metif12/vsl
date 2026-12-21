module util

fn test_bench_line_has_stable_field_order() {
	line := new_bench_line('blas', 'dgemm', 3, '64x64x64', 'pure-v', 1000.0, .flops, 2.0)
	assert line.to_line() == 'VSLBENCH {"suite":"blas","routine":"dgemm","level":3,"size":"64x64x64","backend":"pure-v","elapsed_ns":1.000000000000e+03,"gflops":2.000000000000e+00}'
}

fn test_bandwidth_line_reports_gbps() {
	line := new_bench_line('blas', 'ddot', 1, 'n=10', 'pure-v', 20.0, .bandwidth, 1.5)
	assert line.to_line().contains('"gbps":1.500000000000e+00')
	assert !line.to_line().contains('gflops')
}

fn test_backend_names_are_non_empty() {
	assert blas_backend_name() != ''
	assert lapack_backend_name() != ''
}

fn test_throughput_helpers() {
	assert gflops_from_flops(2_000_000_000.0, 1_000_000_000.0) == 2.0
	assert gbps_from_bytes(2_000_000_000.0, 1_000_000_000.0) == 2.0
	assert gflops_from_flops(10.0, 0.0) == 0.0
	assert gbps_from_bytes(10.0, 0.0) == 0.0
}
