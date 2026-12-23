module lapack64

import math

// The pure-V QR routines store matrices row-major (see PR #353), so these
// helpers index a (row, col) element as row * lda + col.

fn qr_random_rowmajor(m int, n int, seed u64) []f64 {
	mut state := seed
	mut a := []f64{len: m * n}
	for idx in 0 .. m * n {
		state = state * 6364136223846793005 + 1442695040888963407
		a[idx] = f64((state >> 33) % 2001) / 1000.0 - 1.0
	}
	return a
}

fn qr_max_abs_diff(a []f64, b []f64) f64 {
	assert a.len == b.len
	mut worst := 0.0
	for idx in 0 .. a.len {
		d := math.abs(a[idx] - b[idx])
		if d > worst {
			worst = d
		}
	}
	return worst
}

// qr_naive_gemm multiplies row-major a (m×k, lda) by row-major b (k×n, ldb)
// with scalar loops.
fn qr_naive_gemm(m int, n int, k int, a []f64, lda int, b []f64, ldb int) []f64 {
	mut c := []f64{len: m * n}
	for i in 0 .. m {
		for j in 0 .. n {
			mut sum := 0.0
			for l in 0 .. k {
				sum += a[i * lda + l] * b[l * ldb + j]
			}
			c[i * n + j] = sum
		}
	}
	return c
}

// qr_build_q expands the reflectors stored by dgeqrf into the full m×m
// orthonormal Q = H_0 * H_1 * ... * H_{k-1}, applying them in reverse order.
fn qr_build_q(m int, n int, a []f64, lda int, tau []f64) []f64 {
	k := math.min(m, n)
	mut q := []f64{len: m * m}
	for i in 0 .. m {
		q[i * m + i] = 1.0
	}
	mut work := []f64{len: m}
	mut v := []f64{len: m}
	for i := k - 1; i >= 0; i-- {
		for r in 0 .. i {
			v[r] = 0.0
		}
		v[i] = 1.0
		for r in i + 1 .. m {
			v[r] = a[r * lda + i]
		}
		dlarf(.left, m, m, v, 1, tau[i], mut q, m, mut work)
	}
	return q
}

// qr_extract_r copies the upper trapezoid of the factored a into a full m×n
// row-major R with zeros below the diagonal.
fn qr_extract_r(m int, n int, a []f64, lda int) []f64 {
	mut r := []f64{len: m * n}
	for i in 0 .. m {
		for j in i .. n {
			r[i * n + j] = a[i * lda + j]
		}
	}
	return r
}

// qr_check_factorization runs dgeqrf and asserts that Q*R reconstructs the
// input and that Q is orthonormal.
fn qr_check_factorization(m int, n int, input []f64, label string, tol f64) {
	k := math.min(m, n)
	mut a := input.clone()
	mut tau := []f64{len: k}
	mut work := []f64{len: 1}
	dgeqrf(m, n, mut a, n, mut tau, mut work, -1)
	lwork := int(work[0])
	mut w := []f64{len: lwork}
	dgeqrf(m, n, mut a, n, mut tau, mut w, lwork)

	q := qr_build_q(m, n, a, n, tau)
	r := qr_extract_r(m, n, a, n)
	qr := qr_naive_gemm(m, n, m, q, m, r, n)
	rec_err := qr_max_abs_diff(qr, input)
	assert rec_err < tol, '${label}: Q*R does not reconstruct A (err=${rec_err})'

	mut qt := []f64{len: m * m}
	for i in 0 .. m {
		for j in 0 .. m {
			qt[i * m + j] = q[j * m + i]
		}
	}
	qtq := qr_naive_gemm(m, m, m, qt, m, q, m)
	mut ortho_err := 0.0
	for i in 0 .. m {
		for j in 0 .. m {
			want := if i == j { 1.0 } else { 0.0 }
			d := math.abs(qtq[i * m + j] - want)
			if d > ortho_err {
				ortho_err = d
			}
		}
	}
	assert ortho_err < tol, '${label}: Q is not orthonormal (err=${ortho_err})'
}

fn test_dgeqrf_qr_reconstruction_square() {
	m := 200
	n := 200
	input := qr_random_rowmajor(m, n, 42)
	qr_check_factorization(m, n, input, 'square 200x200', 1e-11)
}

fn test_dgeqrf_qr_reconstruction_tall() {
	m := 260
	n := 140
	input := qr_random_rowmajor(m, n, 43)
	qr_check_factorization(m, n, input, 'tall 260x140', 1e-11)
}

fn test_dgeqrf_qr_reconstruction_wide() {
	m := 90
	n := 160
	input := qr_random_rowmajor(m, n, 44)
	qr_check_factorization(m, n, input, 'wide 90x160', 1e-11)
}

fn test_dgeqrf_qr_reconstruction_rank_deficient() {
	m := 200
	n := 160
	mut input := qr_random_rowmajor(m, n, 45)
	// A zero column, a duplicated column and a run of rank-one columns.
	for i in 0 .. m {
		input[i * n + 3] = 0.0
		input[i * n + 5] = input[i * n + 2]
	}
	for j in 10 .. 20 {
		scale := f64(j - 9)
		for i in 0 .. m {
			input[i * n + j] = input[i * n + 10] * scale
		}
	}
	qr_check_factorization(m, n, input, 'rank deficient 200x160', 1e-11)
}

fn test_dgeqrf_qr_reconstruction_rank_one() {
	m := 60
	n := 45
	mut input := []f64{len: m * n}
	for i in 0 .. m {
		for j in 0 .. n {
			input[i * n + j] = f64(i + 1) * f64(j + 1) / f64(m * n)
		}
	}
	qr_check_factorization(m, n, input, 'rank one 60x45', 1e-11)
}

fn test_dgeqrf_zero_matrix() {
	m := 40
	n := 30
	input := []f64{len: m * n}
	qr_check_factorization(m, n, input, 'zero 40x30', 1e-11)
}

fn test_dgeqrf_matches_dgeqr2() {
	m := 180
	n := 140
	input := qr_random_rowmajor(m, n, 7)
	k := math.min(m, n)
	mut a_blocked := input.clone()
	mut tau_blocked := []f64{len: k}
	mut w_blocked := []f64{len: n * 32}
	dgeqrf(m, n, mut a_blocked, n, mut tau_blocked, mut w_blocked, w_blocked.len)

	mut a_unblocked := input.clone()
	mut tau_unblocked := []f64{len: k}
	mut w_unblocked := []f64{len: n}
	dgeqr2(m, n, mut a_unblocked, n, mut tau_unblocked, mut w_unblocked)

	for i in 0 .. m {
		for j in i .. n {
			d := math.abs(a_blocked[i * n + j] - a_unblocked[i * n + j])
			assert d < 1e-11, 'R differs at (${i},${j}) by ${d}'
		}
	}
	for i in 0 .. k {
		d := math.abs(tau_blocked[i] - tau_unblocked[i])
		assert d < 1e-11, 'tau differs at ${i} by ${d}'
	}
}

fn test_gather_strided_copies_strided_elements() {
	v := [10.0, 99.0, 20.0, 99.0, 30.0, 99.0]
	g := gather_strided(v, 3, 3, 2)
	assert g == [10.0, 20.0, 30.0]

	v_neg := [0.0, 99.0, 30.0, 99.0, 20.0, 99.0, 10.0]
	g_neg := gather_strided(v_neg, 4, 3, -2)
	assert g_neg == [10.0, 20.0, 30.0]
}

// dlarf_left_reference applies H = I - tau*v*vᵀ to a row-major c from the
// left with plain loops, for v stored with stride incv.
fn dlarf_left_reference(mut c []f64, m int, n int, ldc int, v []f64, incv int, tau f64) {
	start_v := if incv < 0 { (m - 1) * -incv } else { 0 }
	mut w := []f64{len: n}
	for j in 0 .. n {
		mut sum := 0.0
		for i in 0 .. m {
			sum += c[i * ldc + j] * v[start_v + i * incv]
		}
		w[j] = sum
	}
	for i in 0 .. m {
		for j in 0 .. n {
			c[i * ldc + j] -= tau * v[start_v + i * incv] * w[j]
		}
	}
}

fn dlarf_left_check(m int, n int, incv int, tau f64) {
	mut c := qr_random_rowmajor(m, n, u64(m * 1000 + n))
	mut c_ref := c.clone()
	v := qr_random_rowmajor(m, math.abs(incv), u64(n * 1000 + m))
	mut work := []f64{len: n}
	dlarf(.left, m, n, v, incv, tau, mut c, n, mut work)
	dlarf_left_reference(mut c_ref, m, n, n, v, incv, tau)
	err := qr_max_abs_diff(c, c_ref)
	assert err < 1e-13, 'dlarf left m=${m} n=${n} incv=${incv} tau=${tau}: err=${err}'
}

fn test_dlarf_left_matches_reference_strided() {
	dlarf_left_check(47, 13, 50, -0.63)
}

fn test_dlarf_left_matches_reference_unit_stride() {
	dlarf_left_check(47, 13, 1, 1.25)
}

fn test_dlarf_left_matches_reference_wide() {
	dlarf_left_check(13, 47, 18, 0.5)
}

fn test_dlarf_left_matches_reference_negative_unit_stride() {
	dlarf_left_check(17, 6, -1, -0.75)
	dlarf_left_check(5, 3, -1, 1.15)
}

fn test_dlarf_left_matches_reference_negative_stride() {
	dlarf_left_check(19, 7, -2, 0.85)
	dlarf_left_check(6, 3, -2, -0.45)
}

fn test_dlarf_left_negative_stride_trailing_zeros() {
	m := 12
	n := 5
	for incv in [-1, -2] {
		mut c := qr_random_rowmajor(m, n, u64(100 + math.abs(incv)))
		mut c_ref := c.clone()
		mut v := qr_random_rowmajor(m, math.abs(incv), u64(200 + math.abs(incv)))
		// Zero out the last two logical elements (stored at the front when incv < 0).
		v[0] = 0.0
		v[math.abs(incv)] = 0.0
		mut work := []f64{len: n}
		dlarf(.left, m, n, v, incv, 0.65, mut c, n, mut work)
		dlarf_left_reference(mut c_ref, m, n, n, v, incv, 0.65)
		err := qr_max_abs_diff(c, c_ref)
		assert err < 1e-13, 'dlarf left trailing zeros incv=${incv}: err=${err}'
	}
}

fn test_dlarf_left_zero_tau_is_noop() {
	m := 21
	n := 9
	c := qr_random_rowmajor(m, n, 3)
	mut c_mut := c.clone()
	mut work := []f64{len: n}
	dlarf(.left, m, n, qr_random_rowmajor(m, 2, 4), 2, 0.0, mut c_mut, n, mut work)
	assert qr_max_abs_diff(c_mut, c) == 0.0
}
