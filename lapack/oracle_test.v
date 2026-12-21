module lapack

// Correctness oracle for the public LAPACK API.
//
// Every case is checked against an analytically known result or an invariant
// (A x = b, A = L L^T, A^T A = R^T R, eigenvalues of a known matrix), so the
// oracle runs in the default pure-V build and in a `-d vsl_lapack_lapacke`
// build alike. With LAPACKE enabled the eigenvalue case is also cross-checked
// against the pure V `lapack64` core.
//
// Explicit tolerances: 1e-12 relative for factorizations and solves. NaN/Inf
// cases assert that non-finite input is never silently turned into a finite,
// plausible-looking answer: either info is non-zero or the output is non-finite.

import math
import vsl.lapack.lapack64

const oracle_tol = 1e-12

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

fn oracle_has_non_finite(v []f64) bool {
	for x in v {
		if math.is_nan(x) || math.is_inf(x, 0) {
			return true
		}
	}
	return false
}

fn test_oracle_dgesv_solves_known_system() {
	// A = [[3,1,2],[1,5,3],[2,3,6]], x = [1,-2,3] -> b = A x = [7,0,14].
	n := 3
	a := [3.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]
	b_orig := [7.0, 0.0, 14.0]
	mut b := b_orig.clone()
	mut ipiv := []int{len: n}
	mut a_work := a.clone()
	info := dgesv(n, 1, mut a_work, n, mut ipiv, mut b, 1)
	assert info == 0, 'dgesv returned info=${info} for a nonsingular system'
	want := [1.0, -2.0, 3.0]
	oracle_assert_close('dgesv solution', b, want, oracle_tol)
	// The residual is the property that actually defines the solution.
	mut residual := []f64{len: n}
	for i in 0 .. n {
		mut s := -b_orig[i]
		for j in 0 .. n {
			s += a[i * n + j] * b[j]
		}
		residual[i] = s
	}
	oracle_assert_close('dgesv residual A x - b', residual, [0.0, 0.0, 0.0], 1e-12)
}

fn test_oracle_dgesv_singular_matrix_reports_info() {
	mut a := [1.0, 2.0, 2.0, 4.0]
	mut b := [1.0, 2.0]
	mut ipiv := []int{len: 2}
	info := dgesv(2, 1, mut a, 2, mut ipiv, mut b, 1)
	assert info > 0, 'dgesv must report a singular matrix, got info=${info} b=${b}'
}

fn test_oracle_dpotrf_reconstructs_matrix() {
	n := 4
	// A = B B^T + n I is symmetric positive definite by construction.
	mut b := []f64{len: n * n}
	for i in 0 .. n {
		for j in 0 .. n {
			b[i * n + j] = math.sin(f64(i) * 0.9 + f64(j) * 0.4) * 0.5
		}
	}
	mut a := []f64{len: n * n}
	for i in 0 .. n {
		for j in 0 .. n {
			mut s := if i == j { f64(n) } else { 0.0 }
			for k in 0 .. n {
				s += b[i * n + k] * b[j * n + k]
			}
			a[i * n + j] = s
		}
	}
	mut a_work := a.clone()
	info := dpotrf(.lower, n, mut a_work, n)
	assert info == 0, 'dpotrf returned info=${info} for a positive definite matrix'
	// Rebuild A from the lower-triangular factor L stored row-major.
	mut rebuilt := []f64{len: n * n}
	for i in 0 .. n {
		for j in 0 .. n {
			mut s := 0.0
			for k in 0 .. n {
				l_ik := if i >= k { a_work[i * n + k] } else { 0.0 }
				l_jk := if j >= k { a_work[j * n + k] } else { 0.0 }
				s += l_ik * l_jk
			}
			rebuilt[i * n + j] = s
		}
	}
	oracle_assert_close('dpotrf L L^T', rebuilt, a, 1e-12)
}

fn test_oracle_dpotrf_rejects_indefinite_matrix() {
	mut a := [1.0, 2.0, 2.0, 1.0]
	info := dpotrf(.lower, 2, mut a, 2)
	assert info > 0, 'dpotrf must reject an indefinite matrix, got info=${info}'
}

fn test_oracle_dgeqrf_preserves_gram_matrix() {
	m := 6
	n := 3
	mut a := []f64{len: m * n}
	for i in 0 .. m {
		for j in 0 .. n {
			a[i * n + j] = math.sin(f64(i) + f64(j) * 0.5) + (if i == j { 3.0 } else { 0.0 })
		}
	}
	a_orig := a.clone()
	mut tau := []f64{len: n}
	info := dgeqrf(m, n, mut a, n, mut tau)
	assert info == 0, 'dgeqrf returned info=${info}'
	// R is the upper triangle of the first n rows; Q is orthogonal, so R^T R = A^T A.
	mut gram_a := []f64{len: n * n}
	mut gram_r := []f64{len: n * n}
	for i in 0 .. n {
		for j in 0 .. n {
			mut sa := 0.0
			for k in 0 .. m {
				sa += a_orig[k * n + i] * a_orig[k * n + j]
			}
			gram_a[i * n + j] = sa
			mut sr := 0.0
			for k in 0 .. n {
				r_ki := if k <= i { a[k * n + i] } else { 0.0 }
				r_kj := if k <= j { a[k * n + j] } else { 0.0 }
				sr += r_ki * r_kj
			}
			gram_r[i * n + j] = sr
		}
	}
	oracle_assert_close('dgeqrf R^T R', gram_r, gram_a, 1e-12)
}

fn test_oracle_dsyev_known_eigenvalues() {
	mut a := [2.0, 1.0, 1.0, 2.0]
	mut w := []f64{len: 2}
	info := dsyev(.ev_compute, .upper, 2, mut a, 2, mut w)
	assert info == 0, 'dsyev returned info=${info}'
	oracle_assert_close('dsyev 2x2 eigenvalues', w, [1.0, 3.0], 1e-14)

	mut a_diag := [3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0]
	mut w_diag := []f64{len: 3}
	info_diag := dsyev(.ev_none, .upper, 3, mut a_diag, 3, mut w_diag)
	assert info_diag == 0, 'dsyev returned info=${info_diag}'
	oracle_assert_close('dsyev diagonal eigenvalues', w_diag, [1.0, 2.0, 3.0], 1e-14)
}

fn test_oracle_dgesv_nan_input_is_not_silently_finite() {
	mut a := [math.nan(), 3.0, 6.0, 3.0]
	mut b := [10.0, 12.0]
	mut ipiv := []int{len: 2}
	info := dgesv(2, 1, mut a, 2, mut ipiv, mut b, 1)
	assert info != 0 || oracle_has_non_finite(b), 'dgesv turned a NaN input into a finite answer: info=${info} b=${b}'
}

fn test_oracle_dpotrf_inf_input_is_not_silently_finite() {
	mut a := [4.0, 2.0, 2.0, math.inf(1)]
	info := dpotrf(.lower, 2, mut a, 2)
	assert info != 0 || oracle_has_non_finite(a), 'dpotrf turned an Inf input into a finite answer: info=${info} a=${a}'
}

fn test_oracle_dgetrf_nan_input_is_not_silently_finite() {
	mut a := [4.0, 3.0, 6.0, math.nan()]
	mut ipiv := []int{len: 2}
	info := dgetrf(2, 2, mut a, 2, mut ipiv)
	assert info != 0 || oracle_has_non_finite(a), 'dgetrf turned a NaN input into a finite answer: info=${info} a=${a}'
}

fn test_oracle_dsyev_matches_pure_v_core() {
	n := 4
	mut a := []f64{len: n * n}
	// Symmetric by construction: dsyev only promises to read the triangle
	// selected by `uplo`, and the row-major LAPACKE wrapper transposes the
	// buffer internally, so a non-symmetric input would hand the two
	// implementations different matrices.
	for i in 0 .. n {
		for j in i .. n {
			val := math.sin(f64(i) * 0.9 + f64(j) * 0.4) * 0.5 +
				(if i == j { f64(n) } else { 0.0 })
			a[i * n + j] = val
			a[j * n + i] = val
		}
	}
	mut a_public := a.clone()
	mut w_public := []f64{len: n}
	info := dsyev(.ev_none, .upper, n, mut a_public, n, mut w_public)
	assert info == 0, 'dsyev returned info=${info}'
	mut a_core := a.clone()
	mut w_core := []f64{len: n}
	mut work := []f64{len: 256}
	lapack64.dsyev(lapack64.EigenVectorsJob.ev_none, .upper, n, mut a_core, n, mut w_core,
		mut work, 256)
	// In a `-d vsl_lapack_lapacke` build this compares LAPACKE with pure V.
	oracle_assert_close('dsyev vs pure V core', w_public, w_core, 1e-10)
}
