# Stability check of the explicit Kelvin-Voigt update

Both solvers (`shear_fdtd` and `shear_fdtd_jax`) now test the time step against
the stability limit of the update before the time loop. The option is
`opts["stability_check"]`, with the values `"raise"` (default), `"warn"` and
`"off"`. A run inside the limit is not changed by the check. The same numbers
are available from `kelvin_voigt_stability(rho, mu, eta, dX, dY, dZ, dT, vel_damp, shape)`.

## The limit

For a mode of the discrete Laplacian with eigenvalue `-lam`, the update is

    u_next = u + k [(1 - B)(u - u_prev) - A u],    k = 1 - vel_damp,

with `A = (mu/rho) dT^2 lam` and `B = (eta/rho) dT lam`. The roots of
`z^2 - [1 + k(1 - A - B)] z + k(1 - B) = 0` stay inside the unit circle when

    A + 2B <= 2 + 2/k    and    k |1 - B| <= 1.

Without velocity damping this is `A + 2B <= 4`, which for `eta = 0` is the usual
condition `c dT sqrt(1/dx^2 + 1/dy^2 + 1/dz^2) <= 1`. The conditions are
evaluated at the largest eigenvalue. For the clamped box that value is
`sum_i (4/dx_i^2) sin^2(pi (n_i - 2) / (2 (n_i - 1)))`. With a stretched
absorbing layer the bound `4 (1/dx^2 + 1/dy^2 + 1/dz^2)` is used.

Details of the implementation:

- For fields, the largest `A + 2B` over the interior voxels is used. This is
  exact for uniform `mu/rho` and `eta/rho` and an estimate otherwise.
- With an absorbing layer the velocity factor is smaller than `1 - vel_damp`
  inside the layer, which only relaxes the limit, so `1 - vel_damp` is used.
- The JAX solver skips the check when `mu`, `rho`, `eta`, `dT` or `vel_damp`
  are tracers (under `jax.grad` or a caller's `jax.jit`), because their values
  are not known then.

## Numerical test

`python validation/validate_stability.py` (NumPy solver, 24 x 22 x 20 grid,
600 steps from random initial displacements, about 10 s). The time step and
the viscosity are set so that `A + 2B` is a given fraction of the limit. The
predicted growth is the largest root for the highest mode. Above the limit
that mode dominates and the measured growth per step agrees with it. Below
the limit the measured value is the decay of the slowest mode in the run, so
the two columns are not expected to agree there.

| 2B share | vel_damp | limit | (A+2B)/limit | A | B | check | growth per step, predicted | measured |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.00 | 4.000 | 0.90 | 3.600 | 0.000 | stable | 1.0000 | 1.0000 |
| 0.0 | 0.00 | 4.000 | 0.98 | 3.920 | 0.000 | stable | 1.0000 | 1.0000 |
| 0.0 | 0.00 | 4.000 | 1.00 | 4.000 | 0.000 | stable | 1.0000 | 1.0017 |
| 0.0 | 0.00 | 4.000 | 1.02 | 4.080 | 0.000 | unstable | 1.3257 | 1.3257 |
| 0.0 | 0.00 | 4.000 | 1.10 | 4.400 | 0.000 | unstable | 1.8633 | 1.8424 |
| 0.5 | 0.00 | 4.000 | 0.90 | 1.800 | 0.900 | stable | 0.5000 | 0.9968 |
| 0.5 | 0.00 | 4.000 | 0.98 | 1.960 | 0.980 | stable | 0.9182 | 0.9967 |
| 0.5 | 0.00 | 4.000 | 1.00 | 2.000 | 1.000 | stable | 1.0000 | 0.9969 |
| 0.5 | 0.00 | 4.000 | 1.02 | 2.040 | 1.020 | unstable | 1.0785 | 1.0785 |
| 0.5 | 0.00 | 4.000 | 1.10 | 2.200 | 1.100 | unstable | 1.3728 | 1.3714 |
| 0.9 | 0.00 | 4.000 | 0.90 | 0.360 | 1.620 | stable | 0.7975 | 0.9959 |
| 0.9 | 0.00 | 4.000 | 0.98 | 0.392 | 1.764 | stable | 0.9555 | 0.9950 |
| 0.9 | 0.00 | 4.000 | 1.00 | 0.400 | 1.800 | stable | 1.0000 | 0.9941 |
| 0.9 | 0.00 | 4.000 | 1.02 | 0.408 | 1.836 | unstable | 1.0444 | 1.0444 |
| 0.9 | 0.00 | 4.000 | 1.10 | 0.440 | 1.980 | unstable | 1.2220 | 1.2217 |
| 0.0 | 0.05 | 4.105 | 0.90 | 3.695 | 0.000 | stable | 0.9747 | 0.9748 |
| 0.0 | 0.05 | 4.105 | 0.98 | 4.023 | 0.000 | stable | 0.9747 | 0.9745 |
| 0.0 | 0.05 | 4.105 | 1.00 | 4.105 | 0.000 | stable | 1.0000 | 1.0000 |
| 0.0 | 0.05 | 4.105 | 1.02 | 4.187 | 0.000 | unstable | 1.2936 | 1.2936 |
| 0.0 | 0.05 | 4.105 | 1.10 | 4.516 | 0.000 | unstable | 1.8172 | 1.8001 |
| 0.5 | 0.05 | 4.105 | 0.90 | 1.847 | 0.924 | stable | 0.5509 | 0.9721 |
| 0.5 | 0.05 | 4.105 | 0.98 | 2.012 | 1.006 | stable | 0.9225 | 0.9739 |
| 0.5 | 0.05 | 4.105 | 1.00 | 2.053 | 1.026 | stable | 1.0000 | 1.0000 |
| 0.5 | 0.05 | 4.105 | 1.02 | 2.094 | 1.047 | unstable | 1.0749 | 1.0749 |
| 0.5 | 0.05 | 4.105 | 1.10 | 2.258 | 1.129 | unstable | 1.3577 | 1.3565 |
| 0.9 | 0.02 | 4.041 | 0.90 | 0.364 | 1.637 | stable | 0.7998 | 0.9788 |
| 0.9 | 0.02 | 4.041 | 0.98 | 0.396 | 1.782 | stable | 0.9560 | 0.9872 |
| 0.9 | 0.02 | 4.041 | 1.00 | 0.404 | 1.818 | stable | 1.0000 | 1.0000 |
| 0.9 | 0.02 | 4.041 | 1.02 | 0.412 | 1.855 | unstable | 1.0439 | 1.0439 |
| 0.9 | 0.02 | 4.041 | 1.10 | 0.444 | 2.000 | unstable | 1.2195 | 1.2192 |

Largest difference of predicted and measured growth above the limit: 1.12%

Runs at 0.98 of the limit stay bounded and runs at 1.02 grow, for all six
combinations. The rows with a viscous share of 0.9 and `(A+2B)/limit` of 1.02
have `B < 2` and `A + 2B > 4`. The reference `check_kv_stability` in the
acoustoelastic-inversion project only warns in that range, and the run grows
by 4.4% per step there.

## Existing runs

- The test suite (97 tests before this change) passes with the check on by
  default.
- The transcranial runs of the paper have `A + 2B = 0.57` against a limit of
  4.04, and the QIBA phantom at 1 kPa has 0.16 against 4.00.
- `validation/validate_viscosity.py` with its default `eta = 1.0` and
  `dX = 0.2 mm` has `A + 2B = 7.1`. That case already produced NaN (checked on
  a 24^3 grid with the check off). It now stops with the error message. The
  cases up to `eta = 0.5` are stable. The script was not changed here.
