module lapack64

import math
import vsl.blas

// dlarf applies an elementary reflector H to an m×n matrix C:
//
//  C = H * C  if side == .left
//  C = C * H  if side == .right
//
// H is represented in the form
//
//  H = I - tau * v * vᵀ
//
// where tau is a scalar and v is a vector.
//
// work must have length at least m if side == .left and
// at least n if side == .right.
//
// dlarf is an internal routine. It is exported for testing purposes.
pub fn dlarf(side blas.Side, m int, n int, v []f64, incv int, tau f64, mut c []f64, ldc int, mut work []f64) {
	if side != .left && side != .right {
		panic(bad_side)
	}
	if m < 0 {
		panic(m_lt0)
	}
	if n < 0 {
		panic(n_lt0)
	}
	if incv == 0 {
		panic(zero_inc_v)
	}
	if ldc < math.max(1, n) {
		panic(bad_ld_c)
	}

	if m == 0 || n == 0 {
		return
	}

	applyleft := side == .left
	len_v := if applyleft { m } else { n }

	if v.len < 1 + (len_v - 1) * math.abs(incv) {
		panic(short_v)
	}
	if c.len < (m - 1) * ldc + n {
		panic(short_c)
	}
	if (applyleft && work.len < n) || (!applyleft && work.len < m) {
		panic(short_work)
	}

	mut lastv := -1 // last non-zero element of v
	mut lastc := -1 // last non-zero row/column of C
	if tau != 0 {
		lastv = if applyleft { m - 1 } else { n - 1 }
		mut i := if incv > 0 { lastv * incv } else { 0 }
		// Look for the last non-zero row in v.
		for lastv >= 0 && v[i] == 0 {
			lastv--
			i -= incv
		}
		if applyleft {
			// Scan for the last non-zero column in C[0:lastv, :]
			lastc = iladlc(lastv + 1, n, c, ldc)
		} else {
			// Scan for the last non-zero row in C[:, 0:lastv]
			lastc = iladlr(m, lastv + 1, c, ldc)
		}
	}
	if lastv == -1 || lastc == -1 {
		return
	}

	if applyleft {
		// Form H * C.
		mv := lastv + 1
		nv := lastc + 1
		// Gather strided or negative-increment reflectors into a contiguous vector
		// so the BLAS calls below stream linearly instead of touching one cache
		// line per element or relying on strided rank-1 updates.
		vc := if incv == 1 { v } else { gather_strided(v, m, mv, incv) }
		// w[0:nv] = c[0:mv, 0:nv]ᵀ * v[0:mv]
		blas.dgemv(.trans, mv, nv, 1.0, c, ldc, vc, 1, 0.0, mut work, 1)
		// c[0:mv, 0:nv] -= tau * v[0:mv] * w[0:nv]ᵀ. The row-major AVX2 dgemm
		// performs the rank-one update with far better throughput than dger;
		// dger stays for small blocks where the gemm setup does not pay off.
		if nv >= 4 && mv >= 8 {
			blas.dgemm(.no_trans, .no_trans, mv, nv, 1, -tau, vc, 1, work, nv, 1.0, mut c, ldc)
		} else {
			blas.dger(mv, nv, -tau, vc, 1, work, 1, mut c, ldc)
		}
	} else {
		// Form C * H
		// w[0:lastc+1,1] := c[0:lastc+1,0:lastv+1] * v[0:lastv+1,1]
		blas.dgemv(.no_trans, lastc + 1, lastv + 1, 1.0, c, ldc, v, incv, 0.0, mut work, 1)
		// c[0:lastc+1,0:lastv+1] = c[...] - w[0:lastc+1,0] * v[0:lastv+1,0]ᵀ
		blas.dger(lastc + 1, lastv + 1, -tau, work, 1, v, incv, mut c, ldc)
	}
}

// gather_strided copies the first active n elements of a logical vector of
// length len_v stored in v with stride inc (positive or negative) into a
// contiguous slice.
fn gather_strided(v []f64, len_v int, n int, inc int) []f64 {
	mut g := []f64{len: n}
	start := if inc < 0 { (len_v - 1) * -inc } else { 0 }
	for i in 0 .. n {
		g[i] = v[start + i * inc]
	}
	return g
}
