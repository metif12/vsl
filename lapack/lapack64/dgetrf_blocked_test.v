module lapack64

import math

// DgetrfRng is a deterministic xorshift64 generator so the blocked tests are
// reproducible without depending on the global RNG state.
struct DgetrfRng {
mut:
	state u64
}

fn (mut r DgetrfRng) next() f64 {
	r.state ^= r.state << 13
	r.state ^= r.state >> 7
	r.state ^= r.state << 17
	return f64(r.state >> 11) / f64(u64(1) << 53) * 2.0 - 1.0
}

fn dgetrf_random_matrix(m int, n int) []f64 {
	mut rng := DgetrfRng{ state: 0x9E3779B97F4A7C15 }
	mut a := []f64{len: m * n}
	for i in 0 .. m * n {
		a[i] = rng.next()
	}
	return a
}

// dgetrf_residual returns ||P*A - L*U||_F / ||A||_F for the row-major LU in a.
fn dgetrf_residual(m int, n int, a []f64, lda int, ipiv []int, orig []f64) f64 {
	mn := math.min(m, n)
	mut pa := orig.clone()
	for j in 0 .. mn {
		p := ipiv[j]
		if p != j {
			for c in 0 .. n {
				pa[j * lda + c], pa[p * lda + c] = pa[p * lda + c], pa[j * lda + c]
			}
		}
	}
	mut num := 0.0
	mut den := 0.0
	for i in 0 .. m {
		for j in 0 .. n {
			mut lu := 0.0
			for k in 0 .. mn {
				l := if i > k {
					a[i * lda + k]
				} else if i == k {
					1.0
				} else {
					0.0
				}
				u := if k <= j { a[k * lda + j] } else { 0.0 }
				lu += l * u
			}
			d := pa[i * lda + j] - lu
			num += d * d
			den += orig[i * lda + j] * orig[i * lda + j]
		}
	}
	return math.sqrt(num) / math.sqrt(den)
}

// dgetrf_solve solves A*x = b from the row-major LU in a (P*A = L*U) and
// returns x. b is not modified.
fn dgetrf_solve(n int, a []f64, lda int, ipiv []int, b []f64) []f64 {
	mut x := b.clone()
	for j in 0 .. n {
		p := ipiv[j]
		if p != j {
			x[j], x[p] = x[p], x[j]
		}
	}
	// Forward substitution with the unit lower triangle.
	for i := 1; i < n; i++ {
		mut s := x[i]
		for k in 0 .. i {
			s -= a[i * lda + k] * x[k]
		}
		x[i] = s
	}
	// Back substitution with the upper triangle.
	for i := n - 1; i >= 0; i-- {
		mut s := x[i]
		for k in i + 1 .. n {
			s -= a[i * lda + k] * x[k]
		}
		x[i] = s / a[i * lda + i]
	}
	return x
}

fn test_dgetrf_blocked_residual() {
	n := 100 // larger than dgetrf_block_size, so the blocked path runs
	a0 := dgetrf_random_matrix(n, n)
	mut a := a0.clone()
	mut ipiv := []int{len: n}
	ok := dgetrf(n, n, mut a, n, mut ipiv)
	assert ok, 'dgetrf should succeed for a well-conditioned random matrix'
	res := dgetrf_residual(n, n, a, n, ipiv, a0)
	assert res < 1e-12, 'blocked LU residual ${res} is too large'
	for i, p in ipiv {
		assert p >= i && p < n, 'invalid pivot ${p} at position ${i}'
	}
}

fn test_dgetrf_blocked_solves_system() {
	n := 100
	a0 := dgetrf_random_matrix(n, n)
	mut a := a0.clone()
	mut ipiv := []int{len: n}
	ok := dgetrf(n, n, mut a, n, mut ipiv)
	assert ok
	mut x := []f64{len: n}
	for i in 0 .. n {
		x[i] = f64(i % 7) - 3.0
	}
	mut b := []f64{len: n}
	for i in 0 .. n {
		mut s := 0.0
		for j in 0 .. n {
			s += a0[i * n + j] * x[j]
		}
		b[i] = s
	}
	got := dgetrf_solve(n, a, n, ipiv, b)
	mut maxdiff := 0.0
	for i in 0 .. n {
		maxdiff = math.max(maxdiff, math.abs(got[i] - x[i]))
	}
	assert maxdiff < 1e-10, 'solution error ${maxdiff} is too large'
}

fn test_dgetrf_blocked_matches_unblocked() {
	n := 100
	a0 := dgetrf_random_matrix(n, n)
	mut a := a0.clone()
	mut ipiv := []int{len: n}
	mut b := a0.clone()
	mut ipiv2 := []int{len: n}
	assert dgetrf(n, n, mut a, n, mut ipiv)
	assert dgetf2(n, n, mut b, n, mut ipiv2)
	mut maxdiff := 0.0
	for i in 0 .. n * n {
		maxdiff = math.max(maxdiff, math.abs(a[i] - b[i]))
	}
	assert maxdiff < 1e-12, 'blocked and unblocked LU differ by ${maxdiff}'
}

fn test_dgetrf_blocked_singular() {
	n := 100
	mut a := dgetrf_random_matrix(n, n)
	// A zero column forces an exact zero pivot in the blocked path.
	for i in 0 .. n {
		a[i * n + n / 2] = 0.0
	}
	mut ipiv := []int{len: n}
	ok := dgetrf(n, n, mut a, n, mut ipiv)
	assert !ok, 'dgetrf should report a singular matrix'
}

fn test_dgetrf_blocked_rectangular() {
	m := 100
	n := 60 // tall matrix, lda = n
	a0 := dgetrf_random_matrix(m, n)
	mut a := a0.clone()
	mut ipiv := []int{len: math.min(m, n)}
	ok := dgetrf(m, n, mut a, n, mut ipiv)
	assert ok
	res := dgetrf_residual(m, n, a, n, ipiv, a0)
	assert res < 1e-12, 'blocked rectangular LU residual ${res} is too large'
}

fn test_dgetrf_block_size_boundary() {
	for n in [16, 17, 33] {
		a0 := dgetrf_random_matrix(n, n)
		mut a := a0.clone()
		mut ipiv := []int{len: n}
		ok := dgetrf(n, n, mut a, n, mut ipiv)
		assert ok, 'n=${n} should factor'
		res := dgetrf_residual(n, n, a, n, ipiv, a0)
		assert res < 1e-12, 'n=${n} residual ${res} is too large'
	}
}
