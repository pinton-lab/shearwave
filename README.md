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

def loss(mu):
    u, v = shear_fdtd_jax(
        bx, by, bz, rho, mu, dX, dY, dZ, dT, nT,
        opts={"env_t": env_t, "eta": 0.5, "checkpoint_every": 25},
    )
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

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
