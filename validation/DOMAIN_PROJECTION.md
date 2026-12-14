# Projection on a masked domain and projection of the acceleration

Item 4 of the physics plan. Runs without `opts["domain"]` are unchanged
unless the new options are set.

- `DomainProjector(shape, spacing, domain)`: the divergence-free projection
  `P = I - D^T (D D^T)^+ D` on a masked domain. `D` is the central-difference
  divergence of the field restricted to the domain, evaluated on the domain
  dilated by one cell, so `P f` also has no flux through the surface. `P` is
  an orthogonal projector and is its own adjoint. The system is solved by
  conjugate gradients in double precision, preconditioned with the inverse
  of the symbol of `D D^T` on the periodic box (two FFTs per iteration).
- `opts["force_projection"]`: `"box"` (the projection as before, default
  without a domain) or `"domain"` (default with `opts["domain"]`).
- `opts["incompressible"]`: `"force"` (default, only the force is projected)
  or `"acc"` (the acceleration of each step is projected, one Poisson solve
  per step, warm-started from the previous pressure).
- `opts["slip_normal_removal"]` (default True): False skips the removal of
  the normal component at a slip wall.
- Both solvers. In JAX the projection runs in single precision
  (`opts["projection_tol_jax"]`, default 1e-6) and supports reverse-mode
  differentiation only.

Two safeguards were needed in the conjugate gradients. When the field is
already divergence-free the right-hand side consists of rounding errors and
is not in the range of the singular operator. The iteration now stops at an
absolute level of `max(1e-6 tol, 10 eps) |f| / dx` and returns the iterate
of lowest residual. Without them the single-precision solve diverged in the
first step of an `"acc"` run.

## Validation

`python validation/validate_domain_projection.py` (CPU, 4 threads, about 12
minutes). Sphere of radius 10 mm, `c_s = 2 m/s`, `eta = 0.5 Pa s`, Gaussian
push along z for 1 ms, 2 mm off centre, run for 12 ms. "div" is the norm of
the trace of the strain over the norm of the strain. "discrete div" is the
norm of `D u` times `dx` over the norm of `u`.

### Projector

| R / dx | Solver | Iterations | Time (s) | div(P f) / div(f) | Self-adjoint error | P P f - P f |
|---|---|---|---|---|---|---|
| 12 | CG | 93 | 0.14 | 8.4e-09 | 2.0e-08 | 3.1e-09 |
| 12 | preconditioned CG | 26 | 0.10 | 6.2e-09 | 1.4e-08 | 2.1e-09 |
| 16 | CG | 108 | 0.34 | 9.8e-09 | 8.2e-07 | 2.7e-09 |
| 16 | preconditioned CG | 26 | 0.18 | 9.2e-09 | 1.0e-08 | 2.6e-09 |
| 24 | CG | 153 | 1.32 | 9.8e-09 | 2.4e-07 | 2.4e-09 |
| 24 | preconditioned CG | 27 | 0.55 | 9.2e-09 | 1.2e-09 | 1.6e-09 |

The preconditioner keeps the iteration count near 26 at all resolutions.

### Force projection against projection of the acceleration

| Wall | Medium | R / dx | Scheme | div at 2.5 ms | change of u at 2.5 ms | div at 12 ms | within 2 cells of the wall | r < R/2 | discrete div | change of u at 12 ms | CG iterations per step | ms per step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clamped | uniform | 12 | force | 0.305 |  | 0.483 | 0.462 | 0.448 | 1.3e-01 |  | 0.0 | 2.9 |
| clamped | uniform | 12 | acc | 0.000 | 48.8% | 0.000 | 0.000 | 0.000 | 3.3e-05 | 65.6% | 22.7 | 56.7 |
| clamped | uniform | 16 | force | 0.326 |  | 0.435 | 0.547 | 0.380 | 8.7e-02 |  | 0.0 | 5.6 |
| clamped | uniform | 16 | acc | 0.000 | 50.7% | 0.000 | 0.000 | 0.000 | 4.5e-05 | 63.3% | 22.6 | 124.0 |
| clamped | uniform | 16 | acc, tolerance 1e-5 | 0.000 | 50.7% | 0.000 | 0.001 | 0.000 | 9.8e-05 | 63.3% | 12.6 | 76.1 |
| clamped | uniform | 24 | force | 0.323 |  | 0.424 | 0.622 | 0.358 | 5.6e-02 |  | 0.0 | 17.2 |
| clamped | uniform | 24 | acc | 0.000 | 48.9% | 0.001 | 0.000 | 0.001 | 8.3e-05 | 63.7% | 22.3 | 454.5 |
| slip | uniform | 12 | force | 0.122 |  | 0.378 | 0.845 | 0.241 | 1.4e-01 |  | 0.0 | 3.4 |
| slip | uniform | 12 | acc | 0.236 | 27.1% | 0.236 | 0.394 | 0.000 | 4.4e-02 | 131.6% | 21.7 | 54.9 |
| slip | uniform | 16 | force | 0.119 |  | 0.337 | 0.756 | 0.198 | 1.2e-01 |  | 0.0 | 6.7 |
| slip | uniform | 16 | acc | 0.221 | 30.1% | 0.228 | 0.409 | 0.000 | 3.4e-02 | 118.8% | 21.6 | 120.0 |
| slip | uniform | 16 | acc, tolerance 1e-5 | 0.221 | 30.1% | 0.228 | 0.409 | 0.000 | 3.4e-02 | 118.8% | 11.7 | 71.7 |
| slip | uniform | 24 | force | 0.117 |  | 0.328 | 0.712 | 0.152 | 9.8e-02 |  | 0.0 | 20.0 |
| slip | uniform | 24 | acc | 0.207 | 32.0% | 0.228 | 0.437 | 0.001 | 2.3e-02 | 107.2% | 21.0 | 436.7 |
| slip, no normal removal | uniform | 12 | force | 0.514 |  | 1.221 | 1.390 | 0.950 | 4.1e-01 |  | 0.0 | 2.8 |
| slip, no normal removal | uniform | 12 | acc | 0.297 | 38.0% | 0.317 | 0.498 | 0.000 | 2.3e-05 | 119.2% | 22.1 | 54.7 |
| slip, no normal removal | uniform | 16 | force | 0.513 |  | 1.215 | 1.351 | 0.945 | 3.5e-01 |  | 0.0 | 5.7 |
| slip, no normal removal | uniform | 16 | acc | 0.279 | 40.8% | 0.304 | 0.507 | 0.000 | 5.5e-05 | 110.1% | 21.9 | 120.1 |
| slip, no normal removal | uniform | 16 | acc, tolerance 1e-5 | 0.279 | 40.8% | 0.304 | 0.507 | 0.000 | 3.4e-04 | 110.1% | 12.0 | 70.8 |
| slip, no normal removal | uniform | 24 | force | 0.477 |  | 1.215 | 1.281 | 0.952 | 2.8e-01 |  | 0.0 | 16.6 |
| slip, no normal removal | uniform | 24 | acc | 0.237 | 41.7% | 0.261 | 0.491 | 0.001 | 1.5e-04 | 104.3% | 21.3 | 401.8 |
| clamped | inclusion | 16 | force | 0.339 |  | 0.446 | 0.646 | 0.254 | 8.7e-02 |  | 0.0 | 4.3 |
| clamped | inclusion | 16 | acc | 0.000 | 49.0% | 0.000 | 0.000 | 0.001 | 9.9e-05 | 59.2% | 21.4 | 104.0 |
| slip, no normal removal | inclusion | 16 | force | 0.508 |  | 1.220 | 1.349 | 0.954 | 3.9e-01 |  | 0.0 | 4.8 |
| slip, no normal removal | inclusion | 16 | acc | 0.284 | 39.7% | 0.349 | 0.509 | 0.002 | 2.3e-04 | 107.3% | 21.0 | 99.8 |

**Clamped wall.** With `"acc"` the trace of the strain is zero to three
decimals everywhere. With `"force"` it is 0.42 to 0.48 of the strain at
12 ms, in the interior as well as at the wall, and does not decrease with
resolution. The two displacement fields differ by about 64%.

**The difference is present before the wave reaches the wall** (0.33 and
49% at 2.5 ms). The pressure of an incompressible medium is set by the wall
at once, and the force-only scheme has no pressure. The effect depends on
the distance of the wall. For the same push and grid spacing in larger
clamped spheres, at 2.5 ms:

| R (mm) | div, force scheme | Change of u, whole sphere | Within 5 mm of the centre |
|---|---|---|---|
| 10 | 0.326 | 50.7% | 35.5% |
| 15 | 0.075 | 14.1% | 5.2% |
| 20 | 0.030 | 6.2% | 1.5% |

The force-only scheme is therefore adequate while the walls are far from
the push and the record ends before the reflections return. In a bounded
region of the size of the push it is not.

**Slip wall.** `"acc"` makes the interior divergence-free (0.000 to 0.001
for `r < R/2`). Within two cells of the wall the trace of the one-sided
strain remains 0.4 to 0.5 of the strain. Two causes were separated.

- The normal-removal step of the slip wall acts after the projection and
  adds divergence in the boundary cells (discrete div 2e-2 to 4e-2). With
  `slip_normal_removal = False` the discrete divergence is 4e-4 or below.
  The projector already removes the flux through the surface.
- The remaining trace comes from the definition of the divergence at the
  wall. The projector uses a central difference with zero outside the
  domain, and the strain at a slip wall uses a one-sided difference. In a
  boundary cell the two differ at first order.

`slip_normal_removal = False` with `"force"` is not a usable combination.
Nothing then keeps the displacement from crossing the wall (div above 1).

**Inclusion** (shear modulus four times higher in a sphere of radius 3 mm).
The results are close to those of the uniform medium.

### Cost

`"acc"` needs 21 to 23 CG iterations per step at `projection_tol = 1e-8`
and takes about 25 times longer per step than `"force"` (455 ms against
17 ms at `R / dx = 24`, 53 cells across, 4 threads). At `projection_tol =
1e-5` it needs 12 iterations per step, and the strain ratios and the
changes of u in the table are the same to the digits shown.

### Solvers and gradient

On a sphere of radius 6.5 cells the NumPy and JAX solvers agree within
2e-4 of the peak displacement for both schemes and both walls. The JAX
gradient with respect to `mu` and the force, with `"acc"` and a slip wall,
agrees with a central difference within 5% (`tests/test_projection_domain.py`).

## Limits and open points

- With a slip wall the strain within two cells of the wall is not
  trace-free. A divergence that is consistent with the one-sided strain
  belongs with the traction-free slip wall proposed in
  `DOMAIN_BOUNDARIES.md`, and would be built at the same time.
- `"acc"` costs one Poisson solve per step, in the backward pass as well.
- The JAX projection has no forward-mode derivative.
- `opts["reproject_every"]` uses the force projector.
