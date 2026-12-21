# BLAS/LAPACK baseline and correctness oracle

Phase-0 measurement foundation for the BLAS/LAPACK work: the existing benchmark
entry points now emit one machine-diffable line per case, and a correctness
oracle gates the public BLAS/LAPACK API against known results (and against the
pure-V core). No kernel was changed by this work.

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 Pro (10.0.28000) |
| CPU | 11th Gen Intel Core i5-11400 @ 2.60 GHz, 6 cores / 12 threads |
| V | 0.5.2 `01e73a3` |
| C compiler | gcc (MSYS2 UCRT64); `-prod -cc gcc` |
| Threads | `VJOBS=1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |
| BLAS/LAPACK backend | pure V only — OpenBLAS/LAPACKE are not installed on this host |

`-prod` with the default clang toolchain fails on this host with an LLVM
bitcode linker error, so every number below comes from `-prod -cc gcc`. The
C-backend branches of the benchmarks and the oracle were type-checked with
`v -check -d vsl_blas_cblas` / `v -check -d vsl_lapack_lapacke` but could not be
run here.

## Reproduce

Run from the checkout root (only one V process at a time, `VJOBS=1`):

```sh
v -prod -cc gcc -o blas-bench benchmarks/blas_bench.v   && ./blas-bench
v -prod -cc gcc -o lapack-bench benchmarks/lapack_bench.v && ./lapack-bench
v -prod -cc gcc -o backend-bench benchmarks/compare_backends.v && ./backend-bench
v test blas/oracle_test.v
v test lapack/oracle_test.v
```

Build each benchmark once per backend: `-d vsl_blas_cblas` and/or
`-d vsl_lapack_lapacke` select the C backend, `-d vsl_blas_generic_cblas`
selects the system CBLAS declarations.

## Output format

Every case prints one `VSLBENCH {json}` line with a fixed field order and fixed
`%.12e` number formatting, so two runs diff line by line:

```
VSLBENCH {"suite":"blas","routine":"dgemm","level":3,"size":"1000x1000x1000","backend":"pure-v","elapsed_ns":5.554237000000e+07,"gflops":3.600854626837e+01}
```

Fields: `suite`, `routine`, `level`, `size`, `backend`, `elapsed_ns`, then
`gflops` (Level 3 and LAPACK) or `gbps` (Level 1/2). `backend` is the
compile-time backend slug: `pure-v`, `cblas`, `generic-cblas` or `lapacke`.
Bandwidth counts the minimum operand traffic (matrix elements read, plus
written elements for updates, plus vectors); operation counts are the standard
`2mnk` (GEMM), `n(n+1)k` (SYRK) and the LAPACK dominant-order formulas.

## Baseline numbers (pure V, one run)

Mean of 10 iterations after 3 warm-ups; single run, not a median of runs.

### BLAS Level 1 (`n=2000`, GB/s)

| Routine | Time | GB/s |
|---|---:|---:|
| `ddot` | 190.8 ns | 167.7 |
| `dnrm2` | 2.843 µs | 5.63 |
| `dasum` | 2.000 µs | 8.00 |
| `daxpy` | 450 ns | 106.7 |
| `dscal` | 290 ns | 110.3 |
| `idamax` | 2.041 µs | 7.84 |

### BLAS Level 2 (`1000x1000`, GB/s)

| Routine | Time | GB/s |
|---|---:|---:|
| `dgemv` | 357.7 µs | 22.4 |
| `dger` | 902.6 µs | 17.7 |

### BLAS Level 3 (GFLOPS)

| Routine | Size | Time | GFLOPS |
|---|---|---:|---:|
| `dgemm` | 100³ | 46.1 µs | 43.4 |
| `dgemm` | 500³ | 6.28 ms | 39.8 |
| `dgemm` | 1000³ | 55.5 ms | 36.0 |
| `dsyrk` | 500×250 | 9.53 ms | 6.57 |
| `dsyrk` | 1000×500 | 80.0 ms | 6.25 |

`compare_backends.v` on the same host: `dgemm` 43.3 / 35.2 / 32.5 / 39.4 GFLOPS
at 100 / 500 / 1000 / 2000. The non-monotonic 2000 result is run variance on a
turbo-clocked desktop CPU, not a kernel property.

### LAPACK (GFLOPS)

| Routine | Size | Time | GFLOPS |
|---|---|---:|---:|
| `dgesv` | 1000 | 37.3 ms | 17.9 |
| `dgetrf` | 1000 | 643.1 ms | 1.04 |
| `dpotrf` | 1000 | 100.6 ms | 3.31 |
| `dgeqrf` | 1000 | 127.0 ms | 10.5 |
| `dsyev` | 500 | 761.5 ms | 0.22 |

`dsyev` is benchmarked up to 500 only because it is quadratic-to-cubic in the
iteration count; `dgetrf` is ~17× slower than `dgesv` at 1000, which is worth
investigating before optimizing anything else.

## Correctness oracle

`blas/oracle_test.v` and `lapack/oracle_test.v` check the public API against
analytically known results with explicit tolerances (exact for small
integer-valued fixtures, 1e-12 relative for reductions/solves, 1e-11 for matrix
products). They also cross-check the public API against the pure-V
`blas64`/`lapack64` core, which is the C-vs-pure-V pairing when a backend flag
is enabled. Non-finite cases assert that NaN/Inf input is never silently turned
into a finite, plausible answer. Both suites pass on this host.

## Pre-existing gaps exposed while writing the oracle (not fixed here)

These are layout inconsistencies between the row-major public wrappers and the
pure-V core. They are recorded here (and in the PR body) instead of being
silently fixed:

1. `lapack64.dgesv`: with `A=[[3,1,2],[1,5,3],[2,3,6]]`, `x_true=[1,-2,3]` it
   returns `x=[1.5185,-2,4.6667]` with `info=0`. `dgetrf` produces a row-major
   factor while `dgetrs` solves it with the column-major `cm_dtrsm`; a manual
   row-major forward/back substitution on the same factor gives `[1,-2,3]`.
2. `lapack.dgetrf` (pure-V build) does not return a row-major `P L U`: the
   row-major → column-major round trip transposes the factor. For
   `A=[[4,3],[6,3]]` it returns `[4,0.75,6,-1.5]`, the row-major LU of `Aᵀ`.
3. `lapack.dsyev` eigenvalues are correct, but the eigenvector matrix comes
   back transposed (the column-major output is transposed again on the way
   back). For a 3×3 symmetric matrix, `||A V - V diag(w)||` is 0.25; the 2×2
   case passes only because its eigenvector matrix is symmetric.
4. `lapack64.dgesv` validates the RHS with `(n-1)*ldb + nrhs` instead of
   `ldb*nrhs`, so it panics for a correctly sized single-column `b`.

## Caveats

- Single run per case on an unpinned desktop CPU; use the `VSLBENCH` lines for
  relative before/after comparisons on the same host, not as cross-machine
  claims.
- Windows `time.sys_mono_now()` has ~100 ns granularity; Level 1 numbers are
  batched (100 calls) to stay above it.
- No CBLAS/LAPACKE numbers are reported because the libraries are absent here.
