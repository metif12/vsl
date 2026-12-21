module lapack64

import math

// dgesv must solve a row-major A x = b for a single-column right-hand side.
fn test_dgesv_row_major_known_solution() {
	// A = [[3,1,2],[1,5,3],[2,3,6]] (row-major), x = [1,-2,3] -> b = [7,0,14].
	mut a := [3.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]
	mut b := [7.0, 0.0, 14.0]
	mut ipiv := []int{len: 3}
	info := dgesv(3, 1, mut a, 3, mut ipiv, mut b, 1)
	assert info == 0, 'dgesv returned info=${info}'
	want := [1.0, -2.0, 3.0]
	for i in 0 .. 3 {
		assert math.abs(b[i] - want[i]) < 1e-12, 'dgesv x[${i}]: got ${b[i]}, want ${want[i]}'
	}
}

// dgesv must pivot: the first diagonal entry is zero here.
fn test_dgesv_requires_pivoting() {
	// A = [[0,2],[1,3]] (row-major), x = [1,2] -> b = [4,7].
	mut a := [0.0, 2.0, 1.0, 3.0]
	mut b := [4.0, 7.0]
	mut ipiv := []int{len: 2}
	info := dgesv(2, 1, mut a, 2, mut ipiv, mut b, 1)
	assert info == 0, 'dgesv returned info=${info}'
	assert math.abs(b[0] - 1.0) < 1e-12, 'dgesv x[0]: got ${b[0]}, want 1'
	assert math.abs(b[1] - 2.0) < 1e-12, 'dgesv x[1]: got ${b[1]}, want 2'
}

// A single-column RHS with ldb == 1 is the standard row-major call and must not
// be rejected by the leading dimension validation.
fn test_dgesv_single_column_rhs_with_ldb_one() {
	mut a := [2.0, 1.0, 1.0, 2.0]
	mut b := [3.0, 3.0]
	mut ipiv := []int{len: 2}
	info := dgesv(2, 1, mut a, 2, mut ipiv, mut b, 1)
	assert info == 0, 'dgesv returned info=${info}'
	assert math.abs(b[0] - 1.0) < 1e-12, 'dgesv x[0]: got ${b[0]}, want 1'
	assert math.abs(b[1] - 1.0) < 1e-12, 'dgesv x[1]: got ${b[1]}, want 1'
}

// dgetrs must solve with the row-major factors produced by dgetrf, in both the
// no-transpose and the transpose case.
fn test_dgetrs_solves_row_major_factors() {
	a_orig := [4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 5.0]
	mut a := a_orig.clone()
	mut ipiv := []int{len: 3}
	assert dgetrf(3, 3, mut a, 3, mut ipiv)
	want := [1.0, -1.0, 2.0]

	// A * x = b.
	mut b := []f64{len: 3}
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			b[i] += a_orig[i * 3 + j] * want[j]
		}
	}
	mut lu := a.clone()
	dgetrs(.no_trans, 3, 1, mut lu, 3, mut ipiv, mut b, 1)
	for i in 0 .. 3 {
		assert math.abs(b[i] - want[i]) < 1e-12, 'dgetrs x[${i}]: got ${b[i]}, want ${want[i]}'
	}

	// Aᵀ * x = b.
	mut b_t := []f64{len: 3}
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			b_t[i] += a_orig[j * 3 + i] * want[j]
		}
	}
	mut lu_t := a.clone()
	mut ipiv_t := ipiv.clone()
	dgetrs(.trans, 3, 1, mut lu_t, 3, mut ipiv_t, mut b_t, 1)
	for i in 0 .. 3 {
		assert math.abs(b_t[i] - want[i]) < 1e-12, 'dgetrs trans x[${i}]: got ${b_t[i]}, want ${want[i]}'
	}
}
