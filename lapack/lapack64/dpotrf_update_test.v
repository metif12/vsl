module lapack64

import math
import vsl.blas

// Regression tests for the blocked dpotrf: the level-3 trailing update, the
// triangle-only reference contract, and the non-positive-definite result.

// spd_coupled returns A = B Bᵀ + n I in column-major order with B dense
// pseudo-random. Unlike a diagonally dominant construction the off-diagonal
// blocks are large, so a skipped trailing update changes the factor by O(1).
fn spd_coupled(n int, seed u64) []f64 {
	mut b := []f64{len: n * n}
	mut state := seed
	for idx in 0 .. n * n {
		state = state * 6364136223846793005 + 1442695040888963407
		b[idx] = f64(state >> 11) / f64(u64(1) << 53) - 0.5
	}
	mut a := []f64{len: n * n}
	for l in 0 .. n {
		for i in 0 .. n {
			mut sum := 0.0
			for k in 0 .. n {
				sum += b[i + k * n] * b[l + k * n]
			}
			a[i + l * n] = sum
		}
		a[l + l * n] += f64(n)
	}
	return a
}

// dpotrf_residual returns ||A - F Fᵀ|| / ||A|| over the referenced triangle,
// with F the lower (or upper) factor.
fn dpotrf_residual(n int, original []f64, factor []f64, ul blas.Uplo) f64 {
	mut tri := []f64{len: n * n}
	for l in 0 .. n {
		for i in 0 .. n {
			keep := if ul == .lower { i >= l } else { i <= l }
			if keep {
				tri[i + l * n] = factor[i + l * n]
			}
		}
	}
	mut recon := []f64{len: n * n}
	if ul == .lower {
		blas.cm_dsyrk(.lower, .no_trans, n, n, 1, tri, n, 0, mut recon, n)
	} else {
		blas.cm_dsyrk(.upper, .trans, n, n, 1, tri, n, 0, mut recon, n)
	}
	mut num := 0.0
	mut den := 0.0
	for l in 0 .. n {
		for i in 0 .. n {
			keep := if ul == .lower { i >= l } else { i <= l }
			if keep {
				d := original[i + l * n] - recon[i + l * n]
				num += d * d
				den += original[i + l * n] * original[i + l * n]
			}
		}
	}
	return math.sqrt(num) / math.sqrt(den)
}

fn test_dpotrf_blocked_matches_unblocked() {
	n := 96
	a := spd_coupled(n, 42)
	mut blocked := a.clone()
	assert dpotrf(.lower, n, mut blocked, n)
	mut unblocked := a.clone()
	assert dpotf2(.lower, n, mut unblocked, n)
	for l in 0 .. n {
		for i in l .. n {
			scale := math.max(1.0, math.abs(unblocked[i + l * n]))
			diff := math.abs(blocked[i + l * n] - unblocked[i + l * n])
			assert diff < 1e-9 * scale, 'blocked and unblocked differ at (${i}, ${l}): ${diff}'
		}
	}
}

fn test_dpotrf_blocked_reconstructs_coupled_lower_and_upper() {
	n := 96
	a := spd_coupled(n, 7)
	for uplo in [blas.Uplo.lower, blas.Uplo.upper] {
		mut factor := a.clone()
		assert dpotrf(uplo, n, mut factor, n)
		res := dpotrf_residual(n, a, factor, uplo)
		assert res < 1e-12, '${uplo} residual ${res}'
	}
}

fn test_dpotrf_non_positive_definite_returns_false() {
	n := 48
	mut a := []f64{len: n * n}
	for l in 0 .. n {
		a[l + l * n] = 1.0
	}
	// Negative pivot in the third panel, past the first blocked update.
	a[40 + 40 * n] = -1.0
	assert !dpotrf(.lower, n, mut a, n)

	mut singular := [1.0, 1.0, 1.0, 1.0]
	assert !dpotrf(.lower, 2, mut singular, 2)
}

fn test_dpotrf_references_only_the_requested_triangle() {
	n := 80
	base := spd_coupled(n, 11)
	nan := math.nan()
	for uplo in [blas.Uplo.lower, blas.Uplo.upper] {
		mut a := base.clone()
		for l in 0 .. n {
			for i in 0 .. n {
				other := if uplo == .lower { i < l } else { i > l }
				if other {
					a[i + l * n] = nan
				}
			}
		}
		assert dpotrf(uplo, n, mut a, n), '${uplo}: NaN in the unreferenced triangle was read'
		res := dpotrf_residual(n, base, a, uplo)
		assert res < 1e-12, '${uplo} residual ${res}'
		for l in 0 .. n {
			for i in 0 .. n {
				keep := if uplo == .lower { i >= l } else { i <= l }
				if keep {
					assert !math.is_nan(a[i + l * n]), 'NaN in the factor at (${i}, ${l})'
				} else {
					assert math.is_nan(a[i + l * n]), 'the other triangle was overwritten at (${i}, ${l})'
				}
			}
		}
	}
}

fn test_dpotrf_lda_larger_than_n() {
	n := 40
	lda := 64
	base := spd_coupled(n, 3)
	mut a := []f64{len: lda * n, init: -12345.0}
	for l in 0 .. n {
		for i in 0 .. n {
			a[i + l * lda] = base[i + l * n]
		}
	}
	assert dpotrf(.lower, n, mut a, lda)
	mut packed := []f64{len: n * n}
	for l in 0 .. n {
		for i in 0 .. n {
			packed[i + l * n] = a[i + l * lda]
		}
	}
	res := dpotrf_residual(n, base, packed, .lower)
	assert res < 1e-12, 'residual with lda > n: ${res}'
	for l in 0 .. n {
		for i in n .. lda {
			assert a[i + l * lda] == -12345.0, 'padding at (${i}, ${l}) was overwritten'
		}
	}
}
