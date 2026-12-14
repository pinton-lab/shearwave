# Precision

Item 6b of the physics plan.

- `opts["precision"]`: `"single"` (default, as before) or `"double"`. It sets
  the precision of the displacement, of the material fields and of the time
  stepping in both solvers. The returned arrays have that precision.
- `opts["projection_precision"]`: precision of the divergence and of the
  gradient in the box projection of the force. It defaults to the value of
  `precision`. With `"double"` and single stepping the force is projected
  in double precision and then rounded once.
- The Poisson solve of the NumPy projection and `DomainProjector` were
  already in double precision.
- JAX: `"double"` needs 64-bit JAX. Without it the solver raises a
  `ValueError` that names `jax.config.update("jax_enable_x64", True)` and
  `JAX_ENABLE_X64=1`.
- A single-precision JAX run under 64-bit JAX failed before this change
  when the time step was a NumPy `float64` scalar (the scan changed type).
  The grid spacings and the time step are now converted to Python floats.

Default runs are unchanged bit for bit: the displacement and velocity of 12
configurations (plain, conservative, symmetric, absorbing layer, slip
domain, `"acc"`, NumPy and JAX) have the same hashes as on the previous
branch.

## Validation

`JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python validation/validate_precision.py`
(CPU, 4 threads, a few minutes).

### Time stepping

Box of 64^3 cells, push of 1 ms, `eta = 0.2 Pa s`, NumPy solver.

| Steps | Stepping | Projection | Difference from double (max, relative to the peak) | ms per step |
|---|---|---|---|---|
| 250 | single | single | 5.8e-07 | 12.5 |
| 250 | single | double | 5.1e-07 | 12.8 |
| 250 | double | double | | 22.1 |
| 1000 | single | single | 9.3e-07 | 10.4 |
| 1000 | single | double | 8.6e-07 | 11.2 |
| 1000 | double | double | | 21.1 |
| 4000 | single | single | 9.3e-07 | 10.5 |
| 4000 | single | double | 9.6e-07 | 10.7 |
| 4000 | double | double | | 19.6 |

The single-precision displacement stays within 1e-6 of the double-precision
one and the difference does not grow between 1000 and 4000 steps. Double
stepping takes about twice as long. The precision of the box projection
does not change the displacement at this level.

### Projection

| Projection | Poisson tolerance | div(P f) dx / abs(f), interior |
|---|---|---|
| single | 1e-05 | 6.9e-07 |
| single | 1e-08 | 1.1e-07 |
| single | 1e-12 | 1.1e-07 |
| double | 1e-05 | 6.8e-07 |
| double | 1e-08 | 7.9e-10 |
| double | 1e-12 | 7.0e-14 |

In single precision the divergence left in the projected force stops at
1e-7 of the force, whatever the tolerance. In double precision it follows
the tolerance. At the default tolerance (1e-5) the two are the same, so
the double projection only pays off with a smaller `poisson_tol`.

### Gradient (JAX)

24^3 cells, 60 steps, gradient with respect to a non-uniform `mu`.

| Loss | Precision | Relative step of the difference | JAX gradient against the central difference (relative error) |
|---|---|---|---|
| random weights on u | single | 1e-02 | 6.0e-03 |
| random weights on u | single | 1e-03 | 1.1e-01 |
| random weights on u | single | 1e-04 | 2.8e-01 |
| random weights on u | single | 1e-05 | 1.6e+00 |
| random weights on u | double | 1e-02 | 5.5e-04 |
| random weights on u | double | 1e-03 | 5.5e-06 |
| random weights on u | double | 1e-04 | 5.4e-08 |
| random weights on u | double | 1e-05 | 1.1e-09 |
| energy of u in a slab | single | 1e-02 | 5.8e-04 |
| energy of u in a slab | single | 1e-03 | 7.7e-03 |
| energy of u in a slab | single | 1e-04 | 1.9e-01 |
| energy of u in a slab | single | 1e-05 | 6.0e-01 |
| energy of u in a slab | double | 1e-02 | 1.7e-04 |
| energy of u in a slab | double | 1e-03 | 1.7e-06 |
| energy of u in a slab | double | 1e-04 | 1.7e-08 |
| energy of u in a slab | double | 1e-05 | 4.1e-09 |

| Loss | Single-precision gradient against the double-precision gradient (relative, L2) |
|---|---|
| random weights on u | 1.0e-06 |
| energy of u in a slab | 5.5e-07 |

The single-precision gradient is correct to 1e-6. What single precision
limits is the check of a gradient against finite differences, which
cannot do better than about 1e-3 to 1e-2. In double precision the same
check reaches 1e-9.

### Solvers

In double precision the NumPy and JAX solvers agree to 1e-15 to 5e-15 of
the peak displacement (1.5e-11 with `"acc"`, the tolerance of the
projection), for the six configurations above
(`tests/test_precision.py`).

## Recommendations

- Single precision is adequate for forward runs and for gradients.
- Use double precision to verify gradients against finite differences,
  and when a divergence below 1e-7 is needed.
- Memory doubles with double stepping.
