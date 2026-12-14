# Non-uniform shear modulus and viscosity

## What the solvers did, and still do by default

The update is `rho u_tt = mu laplace(u) + eta laplace(u_t) + f` with the local
values of `mu` and `eta` (`opts["mu_form"] = "local"`). For uniform `mu` and
`eta` this is exact. At a change of `mu` it imposes continuity of the
displacement gradient instead of the shear stress, so reflection and
transmission coefficients are wrong (tables below).

All validations in this repository and the transcranial cases of the paper use
uniform `mu` and `eta`, where the three forms coincide. Their results do not
change.

## New options (both solvers)

- `opts["mu_form"] = "conservative"` uses `div(mu grad u)` and
  `div(eta grad u_t)`. The modulus is averaged to the cell faces and the
  gradient across a face is the difference of the two cells. For uniform `mu`
  this is the same 7-point Laplacian as before, and runs agree with the local
  form to single-precision rounding (tested, 2e-5).
- `opts["mu_form"] = "symmetric"` uses `div(mu (grad u + grad u^T))`, the
  divergence of the deviatoric stress. The additional part `d_j(mu d_i u_j)`
  uses the central differences of the projection (`divergence_center`,
  `gradient_center`). For uniform `mu` it is therefore the discrete gradient of
  the discrete divergence and vanishes for a projected field.
- `opts["face_average"]` is `"harmonic"` (default) or `"arithmetic"`. The
  harmonic average is zero on the face of a cell with `mu = 0`, so no shear
  stress crosses into a fluid cell.
- Both forms are differentiable in the JAX solver with respect to `mu` and
  `eta`. They are not available with a stretched absorbing layer (the
  damping-only layer, `stretch = 1`, works).
- `stress_divergence`, `face_average_fields` and `cross_term_modulus` are
  exported.

## Properties of the discrete operators (tests/test_variable_mu.py)

- Second-order convergence against the analytic divergence for smooth `u` and
  `mu`, both forms (observed order between 1.8 and 2.2).
- Self-adjoint and negative semi-definite for fields that are zero on the
  walls, both forms and both averages, with a 50-fold contrast and a fluid
  inclusion. On a 10^3 grid with a log-normal modulus and a fluid inclusion
  the asymmetry of the matrix is zero to rounding and the smallest eigenvalue
  of minus the operator is zero.
- Largest eigenvalue, uniform `mu = 1`, `dx = 1`, 10^3 grid: 11.64
  (conservative) and 11.84 (symmetric), both below the bound 12 of the
  Laplacian. The symmetric form therefore has the same time-step limit as the
  existing scheme for uniform `mu`. For the random modulus the largest
  eigenvalue of the symmetric form is 0.2 to 0.3% above that of the
  conservative form. A time step smaller by a factor sqrt(2) is sufficient in
  all cases.
- For the symmetric form with the harmonic average, the cell value used in the
  additional part is the smallest of the six face values. This keeps the
  operator negative semi-definite. It makes that part first-order accurate
  where `mu` has a gradient, and it is zero in the solid cells next to a
  fluid cell. With the arithmetic average the cell value itself is used.

## Reflection and transmission at a plane interface

`python validation/validate_two_layer.py` (NumPy solver, 8 threads, 17 minutes).

The walls are clamped, so the test uses
`u_y = phi(x, t) sin(pi y / Ly) sin(pi z / Lz)`, which is zero on the lateral
walls and reduces the solver exactly to
`rho phi_tt = (mu phi_x)_x - mu kappa^2 phi` for `mu(x)`. With
`k_i = sqrt(omega^2 rho_i / mu_i - kappa^2)`, continuity of `phi` and of the
shear stress `mu phi_x` gives

    R = (mu1 k1 - mu2 k2) / (mu1 k1 + mu2 k2),    T = 2 mu1 k1 / (mu1 k1 + mu2 k2),

which for `kappa = 0` are `(Z1 - Z2)/(Z1 + Z2)` and `2 Z1/(Z1 + Z2)` with
`Z = sqrt(rho mu)`. Continuity of the gradient `phi_x` instead gives
`(k1 - k2)/(k1 + k2)` and `2 k1/(k1 + k2)`.

A Gaussian pulse (wavelength 10 mm in medium 1, lateral width 30 mm) starts
80 mm from the interface. R and T are the ratios of the spectra of the
reflected, transmitted and incident pulses at the centre frequency. No
viscosity or damping.

### mu2 = 4 mu1, rho2 = rho1

Stress-continuous interface: R = -0.2923, T = 0.7077.
Gradient-continuous interface: R = +0.3732, T = 1.3732.

| Points per wavelength | Form | R | T | error of R | error of T |
|---|---|---|---|---|---|
| 10 | local (existing) | +0.3903 | 1.3353 | +0.6826 | +0.6275 |
| 10 | conservative, harmonic | -0.2724 | 0.6980 | +0.0199 | -0.0097 |
| 10 | conservative, arithmetic | -0.2869 | 0.6950 | +0.0054 | -0.0128 |
| 20 | local (existing) | +0.3777 | 1.3666 | +0.6699 | +0.6588 |
| 20 | conservative, harmonic | -0.2871 | 0.7069 | +0.0051 | -0.0009 |
| 20 | conservative, arithmetic | -0.2905 | 0.7062 | +0.0018 | -0.0016 |
| 30 | local (existing) | +0.3754 | 1.3725 | +0.6676 | +0.6648 |
| 30 | conservative, harmonic | -0.2897 | 0.7087 | +0.0025 | +0.0009 |
| 30 | conservative, arithmetic | -0.2911 | 0.7084 | +0.0011 | +0.0006 |

### mu2 = 4 mu1, rho2 = 2 rho1

Stress-continuous interface: R = -0.4665, T = 0.5335.
Gradient-continuous interface: R = +0.1854, T = 1.1854.

| Points per wavelength | Form | R | T | error of R | error of T |
|---|---|---|---|---|---|
| 10 | local (existing) | +0.1986 | 1.1659 | +0.6651 | +0.6324 |
| 10 | conservative, harmonic | -0.4545 | 0.5296 | +0.0120 | -0.0039 |
| 10 | conservative, arithmetic | -0.4645 | 0.5265 | +0.0020 | -0.0070 |
| 20 | local (existing) | +0.1886 | 1.1810 | +0.6551 | +0.6475 |
| 20 | conservative, harmonic | -0.4637 | 0.5327 | +0.0028 | -0.0008 |
| 20 | conservative, arithmetic | -0.4660 | 0.5320 | +0.0005 | -0.0015 |
| 30 | local (existing) | +0.1868 | 1.1836 | +0.6533 | +0.6501 |
| 30 | conservative, harmonic | -0.4652 | 0.5332 | +0.0013 | -0.0003 |
| 30 | conservative, arithmetic | -0.4662 | 0.5329 | +0.0003 | -0.0006 |

- The conservative form converges to the stress-continuous values. At 20
  points per wavelength the errors of R and T are below 0.006, and at 30 below
  0.003.
- The existing local form converges to the gradient-continuous values. R has
  the wrong sign and T is larger than 1.
- The arithmetic average is slightly more accurate than the harmonic one in
  this test. The harmonic one is the default because it gives zero stress at a
  fluid cell (item 5 of the plan).

## Not covered here

- This test does not exercise the symmetric form, because the test field is
  not divergence-free. Without a projection of the acceleration the symmetric
  form is an elastic solid with zero Poisson ratio, which also carries a
  compressional wave at sqrt(2) times the shear speed. Its physical validation
  (oblique incidence against a fine-grid reference) belongs with the
  acceleration projection of item 4.
- With non-uniform `mu`, projecting the force once does not keep the
  displacement divergence-free (item 4).
