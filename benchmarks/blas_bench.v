module main

import vsl.benchmarks.util as benchmark_util
import vsl.blas
import vsl.util

const level1_batch_repetitions = 100

fn main() {
	backend := benchmark_util.blas_backend_name()
	benchmark_util.print_header('BLAS Performance Benchmarks (${backend})')

	// Benchmark configuration
	config := benchmark_util.BenchmarkConfig{
		sizes:       [100, 500, 1000, 2000]
		iterations:  10
		warmup_runs: 3
	}

	// Level 1 BLAS benchmarks
	benchmark_level1(config, backend)

	// Level 2 BLAS benchmarks
	benchmark_level2(config, backend)

	// Level 3 BLAS benchmarks
	benchmark_level3(config, backend)
}

// report_case prints one machine-diffable VSLBENCH line. work is the floating
// point operation count for .flops or the bytes moved for .bandwidth.
fn report_case(routine string, level int, size string, backend string, time_ns f64, work f64, metric benchmark_util.BenchMetric) {
	value := match metric {
		.flops { benchmark_util.gflops_from_flops(work, time_ns) }
		.bandwidth { benchmark_util.gbps_from_bytes(work, time_ns) }
	}
	benchmark_util.new_bench_line('blas', routine, level, size, backend, time_ns, metric, value).emit()
}

fn benchmark_level1(config benchmark_util.BenchmarkConfig, backend string) {
	benchmark_util.print_header('Level 1 BLAS - Vector Operations')
	benchmark_util.print_table_header()

	for size in config.sizes {
		x := benchmark_util.random_vector(size)
		y := benchmark_util.random_vector(size)

		// ddot - dot product
		mut timer := benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			blas.ddot(size, x, 1, y, 1)
		}
		mut checksum := 0.0
		for _ in 0 .. config.iterations {
			started_at := timer.start()
			mut batch_checksum := 0.0
			for _ in 0 .. level1_batch_repetitions {
				batch_checksum += blas.ddot(size, x, 1, y, 1)
			}
			timer.record(started_at)
			checksum += batch_checksum
		}
		mut avg_time := timer.mean_ns(config.iterations * level1_batch_repetitions)
		benchmark_util.print_result('ddot', 'n=${size}', avg_time, 'checksum=${checksum}')
		report_case('ddot', 1, 'n=${size}', backend, avg_time, f64(size) * 16.0, .bandwidth)

		// dnrm2 - Euclidean norm
		timer = benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			blas.dnrm2(size, x, 1)
		}
		checksum = 0.0
		for _ in 0 .. config.iterations {
			started_at := timer.start()
			mut batch_checksum := 0.0
			for _ in 0 .. level1_batch_repetitions {
				batch_checksum += blas.dnrm2(size, x, 1)
			}
			timer.record(started_at)
			checksum += batch_checksum
		}
		avg_time = timer.mean_ns(config.iterations * level1_batch_repetitions)
		benchmark_util.print_result('dnrm2', 'n=${size}', avg_time, 'checksum=${checksum}')
		report_case('dnrm2', 1, 'n=${size}', backend, avg_time, f64(size) * 8.0, .bandwidth)

		// dasum - sum of absolute values
		timer = benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			blas.dasum(size, x, 1)
		}
		checksum = 0.0
		for _ in 0 .. config.iterations {
			started_at := timer.start()
			mut batch_checksum := 0.0
			for _ in 0 .. level1_batch_repetitions {
				batch_checksum += blas.dasum(size, x, 1)
			}
			timer.record(started_at)
			checksum += batch_checksum
		}
		avg_time = timer.mean_ns(config.iterations * level1_batch_repetitions)
		benchmark_util.print_result('dasum', 'n=${size}', avg_time, 'checksum=${checksum}')
		report_case('dasum', 1, 'n=${size}', backend, avg_time, f64(size) * 8.0, .bandwidth)

		// daxpy - y = alpha*x + y
		mut y_copy := y.clone()
		alpha := 1.5
		timer = benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			mut y_warmup := y.clone()
			blas.daxpy(size, alpha, x, 1, mut y_warmup, 1)
		}
		for _ in 0 .. config.iterations {
			y_copy = y.clone()
			started_at := timer.start()
			blas.daxpy(size, alpha, x, 1, mut y_copy, 1)
			timer.record(started_at)
		}
		avg_time = timer.mean_ns(config.iterations)
		benchmark_util.print_result('daxpy', 'n=${size}', avg_time, '')
		report_case('daxpy', 1, 'n=${size}', backend, avg_time, f64(size) * 24.0, .bandwidth)

		// dscal - x = alpha*x
		mut x_copy := x.clone()
		timer = benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			mut x_warmup := x.clone()
			blas.dscal(size, alpha, mut x_warmup, 1)
		}
		for _ in 0 .. config.iterations {
			x_copy = x.clone()
			started_at := timer.start()
			blas.dscal(size, alpha, mut x_copy, 1)
			timer.record(started_at)
		}
		avg_time = timer.mean_ns(config.iterations)
		benchmark_util.print_result('dscal', 'n=${size}', avg_time, '')
		report_case('dscal', 1, 'n=${size}', backend, avg_time, f64(size) * 16.0, .bandwidth)

		// idamax - index of maximum absolute value
		timer = benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			blas.idamax(size, x, 1)
		}
		checksum = 0.0
		for _ in 0 .. config.iterations {
			started_at := timer.start()
			mut batch_checksum := 0.0
			for _ in 0 .. level1_batch_repetitions {
				batch_checksum += f64(blas.idamax(size, x, 1))
			}
			timer.record(started_at)
			checksum += batch_checksum
		}
		avg_time = timer.mean_ns(config.iterations * level1_batch_repetitions)
		benchmark_util.print_result('idamax', 'n=${size}', avg_time, 'checksum=${checksum}')
		report_case('idamax', 1, 'n=${size}', backend, avg_time, f64(size) * 8.0, .bandwidth)
	}
}

fn benchmark_level2(config benchmark_util.BenchmarkConfig, backend string) {
	benchmark_util.print_header('Level 2 BLAS - Matrix-Vector Operations')
	benchmark_util.print_table_header()

	for size in config.sizes {
		m := size
		n := size
		a := benchmark_util.random_matrix(m, n)
		a_flat := util.flatten_row_major(a)
		x := benchmark_util.random_vector(n)
		mut y := benchmark_util.random_vector(m)
		alpha := 1.0
		beta := 0.0

		// dgemv - general matrix-vector multiply
		mut timer := benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			mut y_warmup := benchmark_util.random_vector(m)
			blas.dgemv(.no_trans, m, n, alpha, a_flat, n, x, 1, beta, mut y_warmup, 1)
		}
		for _ in 0 .. config.iterations {
			y = benchmark_util.random_vector(m)
			started_at := timer.start()
			blas.dgemv(.no_trans, m, n, alpha, a_flat, n, x, 1, beta, mut y, 1)
			timer.record(started_at)
		}
		mut avg_time := timer.mean_ns(config.iterations)
		gflops := benchmark_util.calculate_gflops_gemv(m, n, avg_time)
		benchmark_util.print_result('dgemv', '${m}x${n}', avg_time, '${gflops:.2f} GFLOPS')
		report_case('dgemv', 2, '${m}x${n}', backend, avg_time, 8.0 * (f64(m * n) + f64(n) + 2.0 * f64(m)),
			.bandwidth)

		// dger - rank-1 update A += alpha*x*y^T
		mut a_copy := a_flat.clone()
		y_vec := benchmark_util.random_vector(m)
		timer = benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			mut a_warmup := a_flat.clone()
			blas.dger(m, n, alpha, x, 1, y_vec, 1, mut a_warmup, n)
		}
		for _ in 0 .. config.iterations {
			a_copy = a_flat.clone()
			started_at := timer.start()
			blas.dger(m, n, alpha, x, 1, y_vec, 1, mut a_copy, n)
			timer.record(started_at)
		}
		avg_time = timer.mean_ns(config.iterations)
		benchmark_util.print_result('dger', '${m}x${n}', avg_time, '')
		report_case('dger', 2, '${m}x${n}', backend, avg_time, 8.0 * (2.0 * f64(m * n) + f64(m) + f64(n)),
			.bandwidth)
	}
}

fn benchmark_level3(config benchmark_util.BenchmarkConfig, backend string) {
	benchmark_util.print_header('Level 3 BLAS - Matrix-Matrix Operations')
	benchmark_util.print_table_header()

	// Use smaller sizes for Level 3 (more compute-intensive)
	level3_sizes := [100, 200, 500, 1000]

	for size in level3_sizes {
		m := size
		n := size
		k := size
		a := benchmark_util.random_matrix(m, k)
		b_mat := benchmark_util.random_matrix(k, n)
		a_flat := util.flatten_row_major(a)
		b_flat := util.flatten_row_major(b_mat)
		mut c := benchmark_util.random_matrix(m, n)
		mut c_flat := util.flatten_row_major(c)
		alpha := 1.0
		beta := 0.0

		// dgemm - general matrix-matrix multiply
		mut timer := benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			mut c_warmup := benchmark_util.random_matrix(m, n)
			mut c_warmup_flat := util.flatten_row_major(c_warmup)
			blas.dgemm(.no_trans, .no_trans, m, n, k, alpha, a_flat, k, b_flat, n, beta, mut
				c_warmup_flat, n)
		}
		for _ in 0 .. config.iterations {
			c_flat = util.flatten_row_major(benchmark_util.random_matrix(m, n))
			started_at := timer.start()
			blas.dgemm(.no_trans, .no_trans, m, n, k, alpha, a_flat, k, b_flat, n, beta, mut
				c_flat, n)
			timer.record(started_at)
		}
		mut avg_time := timer.mean_ns(config.iterations)
		gflops := benchmark_util.calculate_gflops_gemm(m, n, k, avg_time)
		benchmark_util.print_result('dgemm', '${m}x${n}x${k}', avg_time, '${gflops:.2f} GFLOPS')
		report_case('dgemm', 3, '${m}x${n}x${k}', backend, avg_time, 2.0 * f64(m) * f64(n) * f64(k),
			.flops)

		// dsyrk - symmetric rank-k update
		n_syrk := size
		k_syrk := size / 2
		a_syrk := benchmark_util.random_matrix(n_syrk, k_syrk)
		a_syrk_flat := util.flatten_row_major(a_syrk)
		mut c_syrk := benchmark_util.random_symmetric(n_syrk)
		timer = benchmark_util.BenchmarkTimer{}
		for _ in 0 .. config.warmup_runs {
			mut c_warmup := benchmark_util.random_symmetric(n_syrk)
			blas.dsyrk(.upper, .no_trans, n_syrk, k_syrk, alpha, a_syrk_flat, k_syrk, beta, mut
				c_warmup, n_syrk)
		}
		for _ in 0 .. config.iterations {
			c_syrk = benchmark_util.random_symmetric(n_syrk)
			started_at := timer.start()
			blas.dsyrk(.upper, .no_trans, n_syrk, k_syrk, alpha, a_syrk_flat, k_syrk, beta, mut
				c_syrk, n_syrk)
			timer.record(started_at)
		}
		avg_time = timer.mean_ns(config.iterations)
		benchmark_util.print_result('dsyrk', '${n_syrk}x${k_syrk}', avg_time, '')
		report_case('dsyrk', 3, '${n_syrk}x${k_syrk}', backend, avg_time, f64(n_syrk) * f64(n_syrk + 1) * f64(k_syrk),
			.flops)
	}
}
