# Sequenced separable forces

Both solvers accept a sequence of K force patterns with one envelope each,

    f(x, t) = sum_k P[b_k](x) env_k(t),

where P is the solenoidal projection. Each pattern is projected once before the
time loop. The existing calls are unchanged.

## Use

    opts = {"env_t": env}                       # env has shape (K, n_steps)
    u, v = shear_fdtd(bx, by, bz, rho, mu, dX, dY, dZ, dT, n_steps, opts=opts)
    u, v, frames = shear_fdtd_jax(bx, by, bz, ..., opts=opts, frames=[450, 900, 1350])

- A 2D `env_t` selects the sequenced mode. The force components then have
  shape `(K, nx, ny, nz)`, or `None` for a zero component.
- `frames` (JAX solver) is a list of distinct step counts in `1 .. n_steps`.
  The third output has shape `(len(frames), nx, ny, nz, 3)` and holds the
  displacement after each of these step counts, in increasing order. It also
  works with a single envelope. In the NumPy solver the `callback` gives the
  displacement at any step.
- Patterns whose envelope is zero at a step are skipped at that step. In the
  JAX solver this is done with a table of the active patterns, built when the
  envelopes are known values. When the envelopes are traced (differentiated)
  all the patterns are summed, because the derivative with respect to a zero
  amplitude is not zero.
- The JAX solver is differentiable with respect to the patterns and the
  envelopes. With `opts["checkpoint_every"]` the intervals between frames are
  the checkpointed segments.
- Memory: the projected patterns are stored in single precision, `K * 3 * 4`
  bytes per voxel (3.4 GB for 16 patterns at 260^3).

## Validation

`python validation/validate_sequenced.py` (CPU, one thread, `JAX_PLATFORMS=cpu`).
All runs use uniform `mu`, `rho` and `eta`.

### 1. Linearity (4 patterns, grid 48 x 44 x 40, 300 steps)

| Envelopes | Solver | max difference from the sum of single runs, relative |
|---|---|---|
| one at a time | NumPy | 1.1e-06 |
| one at a time | JAX | 1.1e-06 |
| all active | NumPy | 1.9e-06 |
| all active | JAX | 2.5e-06 |

A run with one pattern and a 2D envelope is bit-identical to the existing
separable run (tested).

### 2. Agreement with `aei.elastic.shear_forward_seq`

Grid 40 x 36 x 32, 4 patterns of which two overlap in time, 240 steps,
`eta = 0.3`, `vel_damp = 0.01`. The reference runs in double precision
(PyTorch, CPU). The repository was imported read-only.

| Step | NumPy, relative max difference | JAX, relative max difference |
|---|---|---|
| 60 | 5.3e-07 | 3.8e-07 |
| 120 | 1.0e-06 | 1.4e-06 |
| 180 | 1.0e-06 | 1.2e-06 |
| 240 | 9.4e-07 | 8.6e-07 |

The differences are at the level of single-precision rounding.

### 3. Cost per step against K (grid 96^3, 120 steps, one CPU thread)

| K | Envelopes | NumPy, ms per step | JAX on CPU, ms per step |
|---|---|---|---|
| 1 | one at a time | 39.3 | 20.2 |
| 4 | one at a time | 39.5 | 22.9 |
| 4 | all active | 45.3 | 23.6 |
| 16 | one at a time | 37.3 | 31.3 |
| 16 | all active | 60.5 | 43.4 |

With envelopes that do not overlap, the NumPy cost per step does not depend
on K. The JAX cost on the CPU rises by about 50% from K = 1 to K = 16. With
16 patterns active at once the step costs 1.5 times (NumPy) and 2.1 times
(JAX) the single-pattern step. Timings on a GPU are not included (item 6c of
the plan).

### Gradients

`tests/test_sequenced.py::test_jax_gradients` checks, with and without
checkpointing, that the reverse-mode gradient with respect to the patterns and
the envelopes agrees with the forward-mode directional derivative (relative
tolerance 2e-3 in single precision) and with finite differences (5e-3).
