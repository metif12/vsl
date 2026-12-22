module lapack64

import math
import vsl.blas

// dpotrf_block_size is the block width used by the blocked Cholesky. The
// trailing update is the only part that runs at BLAS-3 speed; the panel
// updates (dsyrk, dtrsm) are scalar loops whose cost grows with the block
// width. 16 measured best (within one percent) at n = 500, 1000 and 2000
// against 8, 12, 20, 24, 32, 48 and 64.
const dpotrf_block_size = 16

// dpotrf computes the Cholesky factorization of an n×n symmetric positive
// definite matrix stored in column-major order in a with leading dimension lda.
//
// If ul == .lower the factorization is a = L Lᵀ and only the lower triangle of a
// is referenced and updated. If ul == .upper the factorization is a = Uᵀ U and
// only the upper triangle of a is referenced and updated. The other triangle is
// left untouched.
//
// dpotrf returns false if the matrix is not positive definite, true otherwise.
pub fn dpotrf(ul blas.Uplo, n int, mut a []f64, lda int) bool {
	if ul != .upper && ul != .lower {
		panic(bad_uplo)
	}
	if n < 0 {
		panic(n_lt0)
	}
	if lda < math.max(1, n) {
		panic(bad_ld_a)
	}

	// Quick return if possible.
	if n == 0 {
		return true
	}

	if a.len < (n - 1) * lda + n {
		panic(short_a)
	}

	if ul == .lower {
		return dpotrf_lower(n, mut a, lda)
	}

	// Only the upper triangle is referenced for .upper. Mirror it into the
	// lower triangle of a workspace, run the single lower-triangular blocked
	// kernel on it, and mirror the factor back.
	mut w := []f64{len: (n - 1) * lda + n}
	for l in 0 .. n {
		for i in 0 .. l + 1 {
			w[l + i * lda] = a[i + l * lda]
		}
	}
	ok := dpotrf_lower(n, mut w, lda)
	for l in 0 .. n {
		for i in 0 .. l + 1 {
			a[i + l * lda] = w[l + i * lda]
		}
	}
	return ok
}

// dpotrf_lower factors the lower triangle of a in place, a = L Lᵀ. The strict
// upper triangle is never read or written.
//
// The block update A21 -= L21 L11ᵀ is a column-major matrix product, but the
// pure-V BLAS column-major dgemm is a scalar triple loop while the row-major
// dgemm dispatches to a packed AVX2/FMA kernel. The product is therefore
// evaluated in row-major form, A21ᵀ -= L11 L21ᵀ, by swapping the operands and
// the transpose flags. L11ᵀ is copied into a contiguous scratch buffer first so
// that only the lower triangle of a is read.
fn dpotrf_lower(n int, mut a []f64, lda int) bool {
	nb := dpotrf_block_size
	if n <= nb {
		return dpotf2(.lower, n, mut a, lda)
	}

	// s holds L11ᵀ (j×jb at most, leading dimension nb).
	mut s := []f64{len: n * nb}
	// saved holds the strict upper triangle of the jb×jb diagonal block, which
	// the dgemm based diagonal update would otherwise overwrite.
	mut saved := []f64{len: nb * (nb + 1) / 2}
	for j := 0; j < n; j += nb {
		jb := math.min(nb, n - j)

		// s = L11ᵀ, read from the lower triangle of a only.
		for l in 0 .. j {
			for i in 0 .. jb {
				s[l * nb + i] = a[(j + i) + l * lda]
			}
		}

		// A11 -= L11 L11ᵀ, keeping the strict upper triangle of the block.
		mut p := 0
		for c in 0 .. jb {
			for r in 0 .. c {
				saved[p] = a[(j + r) + (j + c) * lda]
				p++
			}
		}
		blas.dgemm(.trans, .no_trans, jb, jb, j, -1, s, nb, s, nb, 1, mut a[j * lda + j..], lda)
		p = 0
		for c in 0 .. jb {
			for r in 0 .. c {
				a[(j + r) + (j + c) * lda] = saved[p]
				p++
			}
		}

		if !dpotf2(.lower, jb, mut a[j * lda + j..], lda) {
			return false
		}

		if j + jb < n {
			// A21 -= L21 L11ᵀ.
			blas.dgemm(.trans, .no_trans, jb, n - j - jb, j, -1, s, nb, a[j + jb..], lda, 1,
				mut a[j * lda + j + jb..], lda)
			// A21 := A21 inv(L11ᵀ).
			blas.cm_dtrsm(.right, .lower, .trans, .non_unit, n - j - jb, jb, 1, a[j * lda + j..],
				lda, mut a[j * lda + j + jb..], lda)
		}
	}
	return true
}
