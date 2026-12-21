module lapack

import math

// close_enough reports whether every element of got matches want within tol.
fn close_enough(got []f64, want []f64, tol f64) bool {
	if got.len != want.len {
		return false
	}
	for i in 0 .. want.len {
		scale := if math.abs(want[i]) > 1.0 { math.abs(want[i]) } else { 1.0 }
		if math.abs(got[i] - want[i]) > tol * scale {
			return false
		}
	}
	return true
}

// dgetrf must return a row-major P L U factorization of the row-major input.
fn test_dgetrf_returns_row_major_plu() {
	a_orig := [4.0, 3.0, 6.0, 3.0]
	mut a := a_orig.clone()
	mut ipiv := []int{len: 2}
	info := dgetrf(2, 2, mut a, 2, mut ipiv)
	assert info == 0, 'dgetrf returned info=${info}'

	// Rebuild L*U from the factor.
	mut lu := []f64{len: 4}
	for i in 0 .. 2 {
		for j in 0 .. 2 {
			mut s := 0.0
			for k in 0 .. 2 {
				l := if k < i {
					a[i * 2 + k]
				} else if k == i {
					1.0
				} else {
					0.0
				}
				u := if k <= j { a[k * 2 + j] } else { 0.0 }
				s += l * u
			}
			lu[i * 2 + j] = s
		}
	}

	// Apply the row interchanges to A in the order dgetrf performed them.
	mut pa := a_orig.clone()
	for k in 0 .. 2 {
		p := ipiv[k] - 1 // ipiv is 1-based on the public API
		if p != k {
			for j in 0 .. 2 {
				pa[k * 2 + j], pa[p * 2 + j] = pa[p * 2 + j], pa[k * 2 + j]
			}
		}
	}
	assert close_enough(lu, pa, 1e-14), 'P L U = ${lu}, want P A = ${pa} (factor ${a}, ipiv ${ipiv})'
}

// dgetrf on a matrix that needs pivoting, checked through the same reconstruction.
fn test_dgetrf_row_major_plu_with_pivoting() {
	a_orig := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]
	mut a := a_orig.clone()
	mut ipiv := []int{len: 3}
	info := dgetrf(3, 3, mut a, 3, mut ipiv)
	assert info == 0, 'dgetrf returned info=${info}'

	mut lu := []f64{len: 9}
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			mut s := 0.0
			for k in 0 .. 3 {
				l := if k < i {
					a[i * 3 + k]
				} else if k == i {
					1.0
				} else {
					0.0
				}
				u := if k <= j { a[k * 3 + j] } else { 0.0 }
				s += l * u
			}
			lu[i * 3 + j] = s
		}
	}

	mut pa := a_orig.clone()
	for k in 0 .. 3 {
		p := ipiv[k] - 1
		if p != k {
			for j in 0 .. 3 {
				pa[k * 3 + j], pa[p * 3 + j] = pa[p * 3 + j], pa[k * 3 + j]
			}
		}
	}
	assert close_enough(lu, pa, 1e-14), 'P L U = ${lu}, want P A = ${pa} (factor ${a}, ipiv ${ipiv})'
}

// dsyev must return orthonormal eigenvectors as the columns of the row-major
// output, each satisfying A v = lambda v.
fn test_dsyev_returns_row_major_eigenvectors() {
	a_orig := [4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]
	mut a := a_orig.clone()
	mut w := []f64{len: 3}
	info := dsyev(.ev_compute, .upper, 3, mut a, 3, mut w)
	assert info == 0, 'dsyev returned info=${info}'

	// V^T V = I for the row-major V.
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			mut s := 0.0
			for k in 0 .. 3 {
				s += a[k * 3 + i] * a[k * 3 + j]
			}
			expect := if i == j { 1.0 } else { 0.0 }
			assert math.abs(s - expect) < 1e-12, 'V is not orthonormal at (${i},${j}): ${s}'
		}
	}

	// A V = V diag(w): column j of V is the eigenvector for w[j].
	for i in 0 .. 3 {
		for j in 0 .. 3 {
			mut s := 0.0
			for k in 0 .. 3 {
				s += a_orig[i * 3 + k] * a[k * 3 + j]
			}
			want := w[j] * a[i * 3 + j]
			assert math.abs(s - want) < 1e-10, 'A V != V diag(w) at (${i},${j}): ${s} != ${want} (w=${w})'
		}
	}

	assert w[0] <= w[1] && w[1] <= w[2], 'eigenvalues must be sorted: ${w}'
	assert math.abs(w[0] + w[1] + w[2] - 15.0) < 1e-10, 'eigenvalue sum must equal the trace: ${w}'
}
