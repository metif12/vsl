module blas

// Correctness oracle for the public BLAS API.
//
// Every case is checked against an analytically known result, so the oracle
// runs in the default pure-V build and in a `-d vsl_blas_cblas` build alike.
// The cross-check cases additionally compare the public API with the pure V
// `blas64` core; in a CBLAS build that comparison is the pure-V-vs-C oracle,
// and in the default build it checks the wrapper against its core.
//
// Tolerances are explicit per case: exact for small integer-valued fixtures,
// 1e-12 relative for reductions, 1e-11 for matrix products whose accumulation
// order differs between kernels.

import math
import vsl.blas.blas64

const oracle_tol = 1e-12
const oracle_gemm_tol = 1e-11

fn oracle_assert_scalar(label string, got f64, want f64, tol f64) {
	scale := if math.abs(want) > 1.0 { math.abs(want) } else { 1.0 }
	diff := math.abs(got - want)
	assert diff <= tol * scale, '${label}: got ${got:.17g}, want ${want:.17g} (|diff| ${diff:.3g} > ${tol:.3g} * ${scale:.3g})'
}

fn oracle_assert_close(label string, got []f64, want []f64, tol f64) {
	assert got.len == want.len, '${label}: length ${got.len} != ${want.len}'
	for i in 0 .. want.len {
		scale := if math.abs(want[i]) > 1.0 { math.abs(want[i]) } else { 1.0 }
		diff := math.abs(got[i] - want[i])
		assert diff <= tol * scale, '${label}[${i}]: got ${got[i]:.17g}, want ${want[i]:.17g} (|diff| ${diff:.3g} > ${tol:.3g} * ${scale:.3g})'
	}
}

// oracle_sequence is a deterministic, reproducible fixture in [-1, 1].
fn oracle_sequence(n int, offset f64) []f64 {
	mut out := []f64{len: n}
	for i in 0 .. n {
		out[i] = math.sin(f64(i) * 0.7 + offset)
	}
	return out
}

// oracle_strided interleaves zeros so that stride-2 access reads v in order.
fn oracle_strided(v []f64) []f64 {
	mut out := []f64{len: 2 * v.len}
	for i in 0 .. v.len {
		out[2 * i] = v[i]
	}
	return out
}

fn test_oracle_level1_known_answers() {
	x := [1.0, 2.0, 3.0]
	y := [4.0, 5.0, 6.0]
	oracle_assert_scalar('ddot', ddot(3, x, 1, y, 1), 32.0, 0.0)
	// Strided access: only every second element participates.
	oracle_assert_scalar('ddot strided', ddot(3, [1.0, 9.0, 2.0, 9.0, 3.0], 2, [4.0, 9.0, 5.0,
		9.0, 6.0], 2), 32.0, 0.0)
	oracle_assert_scalar('dnrm2', dnrm2(2, [3.0, 4.0], 1), 5.0, 0.0)
	oracle_assert_scalar('dasum', dasum(3, [-1.0, 2.0, -3.0], 1), 6.0, 0.0)
	assert idamax(3, [1.0, -5.0, 3.0], 1) == 1, 'idamax must return the index of the largest |x|'

	mut axpy_y := [3.0, 4.0]
	daxpy(2, 2.0, [1.0, 2.0], 1, mut axpy_y, 1)
	oracle_assert_close('daxpy', axpy_y, [5.0, 8.0], 0.0)

	mut scal_x := [1.0, 2.0]
	dscal(2, 2.0, mut scal_x, 1)
	oracle_assert_close('dscal', scal_x, [2.0, 4.0], 0.0)
}

fn test_oracle_level2_known_answers() {
	// Row-major A = [[1, 2, 3], [4, 5, 6]].
	a := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
	x := [1.0, 2.0, 3.0]
	mut y := [0.0, 0.0]
	dgemv(.no_trans, 2, 3, 1.0, a, 3, x, 1, 0.0, mut y, 1)
	oracle_assert_close('dgemv no_trans', y, [14.0, 32.0], 0.0)

	mut y_beta := [1.0, 1.0]
	dgemv(.no_trans, 2, 3, 1.0, a, 3, x, 1, 1.0, mut y_beta, 1)
	oracle_assert_close('dgemv beta', y_beta, [15.0, 33.0], 0.0)

	mut y_trans := [0.0, 0.0, 0.0]
	dgemv(.trans, 2, 3, 1.0, a, 3, [1.0, 1.0], 1, 0.0, mut y_trans, 1)
	oracle_assert_close('dgemv trans', y_trans, [5.0, 7.0, 9.0], 0.0)

	mut ger_a := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	dger(2, 3, 2.0, [1.0, 2.0], 1, [3.0, 4.0, 5.0], 1, mut ger_a, 3)
	oracle_assert_close('dger', ger_a, [6.0, 8.0, 10.0, 12.0, 16.0, 20.0], 0.0)
}

fn test_oracle_level3_known_answers() {
	// A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]] -> C = [[19, 22], [43, 50]].
	a := [1.0, 2.0, 3.0, 4.0]
	b := [5.0, 6.0, 7.0, 8.0]
	mut c := []f64{len: 4}
	dgemm(.no_trans, .no_trans, 2, 2, 2, 1.0, a, 2, b, 2, 0.0, mut c, 2)
	oracle_assert_close('dgemm', c, [19.0, 22.0, 43.0, 50.0], 0.0)

	// beta != 0 keeps the previous contents scaled.
	mut c_beta := [1.0, 1.0, 1.0, 1.0]
	dgemm(.no_trans, .no_trans, 2, 2, 2, 1.0, a, 2, b, 2, 2.0, mut c_beta, 2)
	oracle_assert_close('dgemm beta', c_beta, [21.0, 24.0, 45.0, 52.0], 0.0)

	// Upper symmetric rank-k update: C = A A^T, only the upper triangle written.
	mut c_syrk := []f64{len: 4}
	dsyrk(.upper, .no_trans, 2, 2, 1.0, a, 2, 0.0, mut c_syrk, 2)
	assert c_syrk[0] == 5.0 && c_syrk[1] == 11.0 && c_syrk[3] == 25.0, 'dsyrk upper triangle: ${c_syrk}'
	assert c_syrk[2] == 0.0, 'dsyrk must not write the lower triangle: ${c_syrk}'
}

fn test_oracle_level1_nan_inf() {
	nan := math.nan()
	inf := math.inf(1)
	assert math.is_nan(ddot(2, [nan, 1.0], 1, [1.0, 1.0], 1)), 'ddot must propagate NaN'
	assert math.is_inf(ddot(2, [inf, 1.0], 1, [1.0, 1.0], 1), 0), 'ddot must propagate Inf'
	assert math.is_inf(dnrm2(2, [inf, 1.0], 1), 0), 'dnrm2 must return Inf for an Inf input'
	assert math.is_nan(dasum(2, [nan, -1.0], 1)), 'dasum must propagate NaN'

	mut axpy_y := [1.0, 2.0]
	daxpy(2, 1.0, [inf, 1.0], 1, mut axpy_y, 1)
	assert math.is_inf(axpy_y[0], 0) && axpy_y[1] == 3.0, 'daxpy must propagate Inf: ${axpy_y}'

	mut scal_x := [inf, nan]
	dscal(2, 2.0, mut scal_x, 1)
	assert math.is_inf(scal_x[0], 0) && math.is_nan(scal_x[1]), 'dscal must propagate non-finite values: ${scal_x}'
}

fn test_oracle_level2_nan_inf() {
	nan := math.nan()
	inf := math.inf(1)

	mut y := [0.0, 0.0]
	dgemv(.no_trans, 2, 2, 1.0, [inf, 0.0, 0.0, 1.0], 2, [1.0, 1.0], 1, 0.0, mut y, 1)
	assert math.is_inf(y[0], 0) && y[1] == 1.0, 'dgemv must propagate Inf: ${y}'

	mut y_nan := [0.0, 0.0]
	dgemv(.no_trans, 2, 2, 1.0, [nan, 0.0, 0.0, 1.0], 2, [1.0, 1.0], 1, 0.0, mut y_nan, 1)
	assert math.is_nan(y_nan[0]) && y_nan[1] == 1.0, 'dgemv must propagate NaN: ${y_nan}'

	mut a := [0.0, 0.0, 0.0, 0.0]
	dger(2, 2, 1.0, [inf, 1.0], 1, [1.0, 1.0], 1, mut a, 2)
	assert math.is_inf(a[0], 0) && math.is_inf(a[1], 0) && a[2] == 1.0 && a[3] == 1.0, 'dger must propagate Inf: ${a}'
}

fn test_oracle_level3_nan_inf() {
	nan := math.nan()
	inf := math.inf(1)
	ones := [1.0, 1.0, 1.0, 1.0]

	mut c_inf := []f64{len: 4}
	dgemm(.no_trans, .no_trans, 2, 2, 2, 1.0, [inf, inf, inf, inf], 2, ones, 2, 0.0, mut
		c_inf, 2)
	for i in 0 .. 4 {
		assert math.is_inf(c_inf[i], 0), 'dgemm must propagate Inf: ${c_inf}'
	}

	mut c_nan := []f64{len: 4}
	dgemm(.no_trans, .no_trans, 2, 2, 2, 1.0, [nan, 0.0, 0.0, 1.0], 2, ones, 2, 0.0, mut
		c_nan, 2)
	assert math.is_nan(c_nan[0]) && math.is_nan(c_nan[1]) && c_nan[2] == 1.0 && c_nan[3] == 1.0, 'dgemm must propagate NaN: ${c_nan}'

	mut c_syrk := []f64{len: 4}
	dsyrk(.upper, .no_trans, 2, 2, 1.0, [inf, 0.0, 0.0, 1.0], 2, 0.0, mut c_syrk, 2)
	assert math.is_inf(c_syrk[0], 0) && c_syrk[3] == 1.0, 'dsyrk must propagate Inf: ${c_syrk}'
}

fn test_oracle_matches_pure_v_core_level1() {
	n := 257
	x := oracle_sequence(n, 0.3)
	y := oracle_sequence(n, 1.1)
	oracle_assert_scalar('ddot vs blas64', ddot(n, x, 1, y, 1), blas64.ddot(n, x, 1, y, 1),
		oracle_tol)
	oracle_assert_scalar('dnrm2 vs blas64', dnrm2(n, x, 1), blas64.dnrm2(n, x, 1), oracle_tol)
	oracle_assert_scalar('dasum vs blas64', dasum(n, x, 1), blas64.dasum(n, x, 1), oracle_tol)
	assert idamax(n, x, 1) == blas64.idamax(n, x, 1), 'idamax vs blas64'
	oracle_assert_scalar('ddot strided vs blas64', ddot(n, oracle_strided(x), 2, oracle_strided(y),
		2), blas64.ddot(n, oracle_strided(x), 2, oracle_strided(y), 2), oracle_tol)

	mut axpy_a := y.clone()
	mut axpy_b := y.clone()
	daxpy(n, 1.25, x, 1, mut axpy_a, 1)
	blas64.daxpy(n, 1.25, x, 1, mut axpy_b, 1)
	oracle_assert_close('daxpy vs blas64', axpy_a, axpy_b, oracle_tol)

	mut scal_a := x.clone()
	mut scal_b := x.clone()
	dscal(n, 0.5, mut scal_a, 1)
	blas64.dscal(n, 0.5, mut scal_b, 1)
	oracle_assert_close('dscal vs blas64', scal_a, scal_b, oracle_tol)
}

fn test_oracle_matches_pure_v_core_level2() {
	m := 37
	n := 53
	a := oracle_sequence(m * n, 0.2)
	x := oracle_sequence(n, 0.9)
	y0 := oracle_sequence(m, 0.4)

	mut y_a := y0.clone()
	mut y_b := y0.clone()
	dgemv(.no_trans, m, n, 1.5, a, n, x, 1, 0.75, mut y_a, 1)
	blas64.dgemv(.no_trans, m, n, 1.5, a, n, x, 1, 0.75, mut y_b, 1)
	oracle_assert_close('dgemv vs blas64', y_a, y_b, oracle_tol)

	mut y_t_a := oracle_sequence(n, 0.6)
	mut y_t_b := y_t_a.clone()
	dgemv(.trans, m, n, 1.5, a, n, y0, 1, 0.25, mut y_t_a, 1)
	blas64.dgemv(.trans, m, n, 1.5, a, n, y0, 1, 0.25, mut y_t_b, 1)
	oracle_assert_close('dgemv trans vs blas64', y_t_a, y_t_b, oracle_tol)

	mut ger_a := a.clone()
	mut ger_b := a.clone()
	dger(m, n, 1.25, y0, 1, x, 1, mut ger_a, n)
	blas64.dger(m, n, 1.25, y0, 1, x, 1, mut ger_b, n)
	oracle_assert_close('dger vs blas64', ger_a, ger_b, oracle_tol)
}

fn test_oracle_matches_pure_v_core_level3() {
	m := 33
	n := 27
	k := 45
	a := oracle_sequence(m * k, 0.1)
	b := oracle_sequence(k * n, 0.5)
	c0 := oracle_sequence(m * n, 0.7)

	mut c_a := c0.clone()
	mut c_b := c0.clone()
	dgemm(.no_trans, .no_trans, m, n, k, 1.25, a, k, b, n, 0.5, mut c_a, n)
	blas64.dgemm(.no_trans, .no_trans, m, n, k, 1.25, a, k, b, n, 0.5, mut c_b, n)
	oracle_assert_close('dgemm vs blas64', c_a, c_b, oracle_gemm_tol)

	n_syrk := 31
	k_syrk := 17
	a_syrk := oracle_sequence(n_syrk * k_syrk, 0.8)
	c_syrk0 := oracle_sequence(n_syrk * n_syrk, 0.2)
	mut c_syrk_a := c_syrk0.clone()
	mut c_syrk_b := c_syrk0.clone()
	dsyrk(.upper, .no_trans, n_syrk, k_syrk, 1.5, a_syrk, k_syrk, 0.5, mut c_syrk_a, n_syrk)
	blas64.dsyrk(.upper, .no_trans, n_syrk, k_syrk, 1.5, a_syrk, k_syrk, 0.5, mut c_syrk_b,
		n_syrk)
	oracle_assert_close('dsyrk vs blas64', c_syrk_a, c_syrk_b, oracle_gemm_tol)
}
