# shearwave

A collocated (cell-centered) finite-difference time-domain (FDTD) solver for shear wave propagation in viscoelastic media with Kelvin-Voigt damping.

## Installation

```bash
pip install -e .
```

For JAX GPU acceleration:
```bash
pip install -e ".[jax-gpu]"
```

## Quick start

```python
import numpy as np
from shearwave import shear_fdtd

# Define body force, material properties, grid spacing, time step
u, v = shear_fdtd(bx, by, bz, rho, mu, dX, dY, dZ, dT, nT, opts={})
```

## Features

- 3D collocated (cell-centered) FDTD with central-difference time stepping
- Kelvin-Voigt viscoelastic damping
- Helmholtz-Hodge decomposition for divergence-free force projection
- Conjugate-gradient Poisson solver
- NumPy (CPU) and JAX (GPU/TPU) backends
- Acoustic radiation force computation (plane-wave and Poynting vector)
- Strain tensor and invariant computation
- Acoustic strain and strain gradient analysis
- Gradients of the JAX solver with respect to the force, the material fields and the initial conditions
- Optional absorbing layer on the box faces (grid stretching and graded damping)

## Threads (NumPy solver)

`shear_fdtd` runs on one thread by default. Set `opts["n_threads"]` or the
environment variable `SHEARWAVE_NUM_THREADS` to use more, or pass
`n_threads=-1` for `min(8, available CPUs)`. The result does not depend on the
number of threads.

## Differentiation (JAX solver)

`shear_fdtd_jax` can be differentiated with `jax.grad`, `jax.vjp` and `jax.jvp`
with respect to the body force, `rho`, `mu`, `opts["eta"]`, `opts["env_t"]`,
`opts["initial_u"]`, `opts["initial_v"]`, `dT` and `opts["vel_damp"]`.

```python
import jax
import jax.numpy as jnp
from shearwave import shear_fdtd_jax

opts = {"env_t": env_t, "eta": 0.5, "checkpoint_every": 25}


def loss(mu):
    u, v = shear_fdtd_jax(bx, by, bz, rho, mu, dX, dY, dZ, dT, nT, opts=opts)
    return jnp.sum((u[..., 0] - u_measured) ** 2)


grad_mu = jax.grad(loss)(mu)  # same shape as mu
```

- `opts["checkpoint_every"]` bounds the memory of reverse-mode differentiation.
  The state is stored once per segment of that many steps and each segment is
  recomputed on the backward pass. Without it, two displacement fields are
  stored per time step.
- `opts["projection"]` selects the Helmholtz projection of a separable force,
  `"numpy"` (double-precision CG, not differentiable), `"jax"` (single-precision
  CG, differentiable) or `"none"`. By default `"jax"` is used when a force
  component is differentiated and `"numpy"` otherwise.
- The derivative of the projection is that of the exact Poisson solve. It
  differs from the derivative of the truncated CG iteration by the CG
  truncation error, so use a tight `poisson_tol` and enough
  `poisson_max_iters` when the force gradient matters.

## Non-uniform shear modulus (NumPy and JAX solvers)

By default the elastic term is `mu * laplace(u)` with the local `mu`, which is
exact for uniform `mu` but gives wrong reflection at a change of `mu`.
`opts["mu_form"] = "conservative"` uses `div(mu grad u)` and `"symmetric"` uses
`div(mu (grad u + grad u^T))`, with `mu` and `eta` averaged to the cell faces
(`opts["face_average"]`, harmonic by default). See `validation/VARIABLE_MU.md`.

## Internal boundaries from a mask (NumPy and JAX solvers)

`opts["domain"]` (a boolean mask) confines the medium to a region, with
`opts["domain_bc"] = "clamped"` (default) or `"slip"` on its surface.
`compute_strain_tensor(..., domain=mask)` uses one-sided differences at the
wall. The slip wall with the conservative form is a zero-flux wall, which
differs from a traction-free wall on curved surfaces. See
`validation/DOMAIN_BOUNDARIES.md`.

## Projection on a domain and incompressible steps (NumPy and JAX solvers)

With `opts["domain"]` the force is made divergence-free on the domain
(`DomainProjector`, `opts["force_projection"]`). `opts["incompressible"] =
"acc"` projects the acceleration of each step, which keeps the displacement
divergence-free at the cost of one Poisson solve per step. The default
(`"force"`) is the scheme as before. See `validation/DOMAIN_PROJECTION.md`
for when the difference matters.

## Fluid regions

Cells with `mu = 0`, run with `mu_form = "symmetric"` and
`incompressible = "acc"`, act as an inviscid fluid: no shear stress crosses
the interface and the pressure transmits the normal stress. The fluid
displacement itself has odd-even content and should be excluded from strain
metrics. See `validation/FLUID_REGIONS.md`.

## Precision (NumPy and JAX solvers)

`opts["precision"] = "double"` runs the time stepping in double precision
(default `"single"`). In JAX it needs `jax.config.update("jax_enable_x64",
True)`. `opts["projection_precision"]` sets the precision of the force
projection separately. See `validation/PRECISION.md`.

## GPU timing

On an RTX A6000 the JAX solver takes 3.2 ms per step at 200^3 cells with
viscosity (6.1 ms with the conservative form). On a GPU set
`opts["projection"] = "jax"`: the default NumPy projection takes longer than
the stepping. See `validation/GPU_TIMING.md`.

## Absorbing layer (NumPy and JAX solvers)

The box walls are clamped. `opts["absorbing"]` adds a layer next to the walls
that stretches the grid and damps the velocity, so that a small box behaves
like a larger one. It is off by default.

```python
from shearwave import absorbing_layer, shear_fdtd

layer = {"thickness": 20, "faces": ["x-", "x+", "y-", "y+", "z-", "z+"]}
opts = {"env_t": env_t, "eta": 0.5, "absorbing": layer}
u, v = shear_fdtd(bx, by, bz, rho, mu, dX, dY, dZ, dT, nT, opts=opts)

info = absorbing_layer(bx.shape, (dX, dY, dZ), dT, 2.14, layer)
u_interior = u[info["interior"]]  # the voxels outside the layer
```

- `thickness` (20) is the layer thickness in voxels, `faces` selects the faces
  with a layer (the others stay plain clamped walls), `profile`
  (`"quadratic"`) is the ramp, `stretch` (6) is the cell width at the wall
  relative to the grid spacing, and `reflection` (0.2) or `sigma_max` sets the
  damping strength. `absorbing=True` or an integer thickness uses the defaults.
- The displacement inside the layer is on the stretched grid. Discard the
  layer before computing strain, and keep the body force out of it.
- `stretch=1` gives a damping layer on the regular grid. For slow pushes this
  alone does not improve on clamped walls. See
  `validation/ABSORBING_LAYER.md` for measurements.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
