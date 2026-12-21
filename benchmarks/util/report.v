module util

import math

// bench_prefix marks one machine-diffable benchmark result line. Every line
// carries the same fields in the same order with fixed number formatting, so
// two runs can be compared with a plain text diff.
pub const bench_prefix = 'VSLBENCH '

// BenchMetric selects the throughput field reported for a benchmark case.
pub enum BenchMetric {
	// flops reports GFLOPS; used by Level-3 BLAS and LAPACK routines.
	flops
	// bandwidth reports GB/s; used by Level-1 and Level-2 BLAS routines.
	bandwidth
}

// BenchLine is one benchmark measurement: routine, problem size, backend,
// elapsed time and the derived throughput.
pub struct BenchLine {
pub:
	suite      string
	routine    string
	level      int
	size       string
	backend    string
	elapsed_ns f64
	metric     BenchMetric
	value      f64
}

// new_bench_line builds a result line. value is GFLOPS when metric is
// .flops and GB/s when it is .bandwidth.
pub fn new_bench_line(suite string, routine string, level int, size string, backend string, elapsed_ns f64, metric BenchMetric, value f64) BenchLine {
	return BenchLine{
		suite:      suite
		routine:    routine
		level:      level
		size:       size
		backend:    backend
		elapsed_ns: elapsed_ns
		metric:     metric
		value:      value
	}
}

// blas_backend_name returns the BLAS backend selected at compile time.
pub fn blas_backend_name() string {
	$if vsl_blas_cblas ? {
		return 'cblas'
	} $else $if vsl_blas_generic_cblas ? {
		return 'generic-cblas'
	} $else {
		return 'pure-v'
	}
}

// lapack_backend_name returns the LAPACK backend selected at compile time.
pub fn lapack_backend_name() string {
	$if vsl_lapack_lapacke ? {
		return 'lapacke'
	} $else {
		return 'pure-v'
	}
}

// gflops_from_flops converts a floating-point operation count and a nanosecond
// duration into GFLOPS. A non-positive duration yields zero.
pub fn gflops_from_flops(flops f64, time_ns f64) f64 {
	if time_ns <= 0.0 {
		return 0.0
	}
	return flops / (time_ns * 1e-9) / 1e9
}

// gbps_from_bytes converts a byte count and a nanosecond duration into GB/s
// (decimal gigabytes). A non-positive duration yields zero.
pub fn gbps_from_bytes(bytes f64, time_ns f64) f64 {
	if time_ns <= 0.0 {
		return 0.0
	}
	return bytes / (time_ns * 1e-9) / 1e9
}

fn bench_number(value f64) string {
	if math.is_nan(value) || math.is_inf(value, 0) {
		return 'null'
	}
	return '${value:.12e}'
}

// to_line renders the record with a fixed key order and fixed number format.
pub fn (l BenchLine) to_line() string {
	throughput := if l.metric == .flops {
		'"gflops":${bench_number(l.value)}'
	} else {
		'"gbps":${bench_number(l.value)}'
	}
	return bench_prefix +
		'{"suite":"${l.suite}","routine":"${l.routine}","level":${l.level},"size":"${l.size}","backend":"${l.backend}","elapsed_ns":${bench_number(l.elapsed_ns)},${throughput}}'
}

// emit prints the line on its own line.
pub fn (l BenchLine) emit() {
	println(l.to_line())
}
