# Internal boundaries from a voxel mask

`opts["domain"]` (a boolean mask, True inside the region Omega) confines the
medium to Omega in both solvers. `opts["domain_bc"]` selects the condition on
its surface. The construction follows `BoundedBrain` of the
acoustoelastic-inversion project and reuses the face coefficients of
`opts["mu_form"]`.

- `"clamped"` (default): no slip. The displacement is zero in the cells
  outside Omega. A face between Omega and the outside has the modulus of the
  inside cell.
- `"slip"`: the faces between Omega and the outside have a zero coefficient,
  and after each step the component of the displacement along the surface
  normal is removed in the boundary cells. The normal is minus the gradient
  of the mask smoothed with a Gaussian of one cell (`domain_boundary`).
- With a domain, `mu_form` defaults to `"conservative"`. `"local"` raises.
- `compute_strain_tensor(..., domain=mask)` takes differences only between
  cells of the domain (one-sided at the wall), for use with slip.
- The force is projected on the domain by default
  (`opts["force_projection"]`, see `DOMAIN_PROJECTION.md`).
- Without `opts["domain"]` nothing changes.
- Differentiable in JAX with respect to `mu`, `eta` and the force. The mask is
  a constant.

## Validation: torsional modes of a sphere

`python validation/validate_sphere_modes.py --jax` (CPU, about 2 minutes).
Sphere of radius 10 mm, `c_s = 2 m/s`, no viscosity or damping, started from
the analytic mode, 8 periods. The frequency is measured from the projection of
the displacement on the initial mode, and is given as `k R = omega R / c_s`.

Exact values: clamped wall `j_l(kR) = 0`; traction-free wall
`(l - 1) j_l(kR) - kR j_{l+1}(kR) = 0`. A torsional mode has no normal
displacement, so free slip and traction-free are the same condition for it.

"div" is the norm of the trace of the strain divided by the norm of the
strain, at the end of the run.

### Clamped wall

| l | R / dx | k R measured | exact | error | div, whole sphere | within 2 cells of the wall | r < R/2 |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 4.3152 | 4.4934 | -3.96% | 0.052 | 0.064 | 0.021 |
| 1 | 12 | 4.3797 | 4.4934 | -2.53% | 0.039 | 0.059 | 0.019 |
| 1 | 16 | 4.4060 | 4.4934 | -1.94% | 0.037 | 0.065 | 0.019 |
| 1 | 24 | 4.4352 | 4.4934 | -1.30% | 0.031 | 0.068 | 0.015 |
| 2 | 8 | 5.5205 | 5.7635 | -4.21% | 0.051 | 0.066 | 0.016 |
| 2 | 12 | 5.6107 | 5.7635 | -2.65% | 0.040 | 0.058 | 0.014 |
| 2 | 16 | 5.6505 | 5.7635 | -1.96% | 0.040 | 0.066 | 0.020 |
| 2 | 24 | 5.6891 | 5.7635 | -1.29% | 0.028 | 0.060 | 0.013 |

The error is first order in `dx / R`, about `-0.31 dx / R`, as expected for a
staircase surface. The sign corresponds to a sphere that is larger than the
mask by about a third of a cell.

### Free slip

| Form | l | R / dx | k R measured | traction-free | error | zero-flux | error | div, whole sphere | within 2 cells of the wall | r < R/2 |
|---|---|---|---|---|---|---|---|---|---|---|
| conservative | 1 | 8 | 5.8675 | 5.7635 | +1.81% | 5.9404 | -1.23% | 0.127 | 0.247 | 0.015 |
| conservative | 1 | 12 | 5.9231 | 5.7635 | +2.77% | 5.9404 | -0.29% | 0.068 | 0.281 | 0.005 |
| conservative | 1 | 16 | 5.9320 | 5.7635 | +2.92% | 5.9404 | -0.14% | 0.062 | 0.403 | 0.004 |
| conservative | 1 | 24 | 5.9453 | 5.7635 | +3.15% | 5.9404 | +0.08% | 0.066 | 0.644 | 0.007 |
| conservative | 2 | 8 | 3.2659 | 2.5011 | +30.57% | 3.3421 | -2.28% | 0.105 | 0.124 | 0.055 |
| conservative | 2 | 12 | 3.3066 | 2.5011 | +32.20% | 3.3421 | -1.06% | 0.119 | 0.178 | 0.015 |
| conservative | 2 | 16 | 3.3221 | 2.5011 | +32.83% | 3.3421 | -0.60% | 0.118 | 0.199 | 0.035 |
| conservative | 2 | 24 | 3.3456 | 2.5011 | +33.77% | 3.3421 | +0.11% | 0.146 | 0.284 | 0.018 |
| symmetric | 1 | 8 | 5.7782 | 5.7635 | +0.26% | 5.9404 | -2.73% | 0.235 | 0.292 | 0.027 |
| symmetric | 1 | 12 | 5.7929 | 5.7635 | +0.51% | 5.9404 | -2.48% | 0.041 | 0.122 | 0.008 |
| symmetric | 1 | 16 | 5.7865 | 5.7635 | +0.40% | 5.9404 | -2.59% | 0.064 | 0.229 | 0.008 |
| symmetric | 1 | 24 | 5.7862 | 5.7635 | +0.40% | 5.9404 | -2.59% | 0.036 | 0.220 | 0.015 |
| symmetric | 2 | 8 | 2.6471 | 2.5011 | +5.83% | 3.3421 | -20.80% | 0.130 | 0.159 | 0.082 |
| symmetric | 2 | 12 | 2.6184 | 2.5011 | +4.69% | 3.3421 | -21.65% | 0.150 | 0.211 | 0.013 |
| symmetric | 2 | 16 | 2.5992 | 2.5011 | +3.92% | 3.3421 | -22.23% | 0.154 | 0.240 | 0.010 |
| symmetric | 2 | 24 | 2.5954 | 2.5011 | +3.77% | 3.3421 | -22.34% | 0.188 | 0.335 | 0.011 |

**The slip condition with the conservative form, which is the scheme of
`BoundedBrain`, does not converge to the traction-free frequencies.** Setting
the face coefficients to zero imposes zero flux of each Cartesian component,
`d u_i / d n = 0`. On a curved wall the traction-free condition for tangential
motion is `d u_phi / d r = u_phi / r`. The two differ by the curvature term
`mu u / R`, which does not vanish with the grid spacing. The measured
frequencies converge to the roots of the zero-flux condition
`d j_l(kr) / dr = 0` (within 0.1% at `R / dx = 24`). Against the traction-free
values the error is +3% for the `l = 1` mode and +34% for the lowest `l = 2`
mode. The wall acts as if it applied a tangential traction `mu u / R`.

With `mu_form = "symmetric"` the stress includes `grad u^T`, which contains
the curvature term, and the frequencies are within 0.4% (`l = 1`) and 4%
(`l = 2`) of the traction-free values. They do not converge further, because
the additional part of the symmetric form is switched off in the boundary
cells to keep the operator negative semi-definite.

A slip wall that converges to the traction-free condition needs the full
strain energy in the boundary cells, with one-sided differences inside the
domain. This is not in this pull request (see "Open").

### Divergence

With the clamped wall the ratio is 0.03 to 0.07 and does not decrease with
resolution near the wall. With slip it is 0.06 to 0.19 over the sphere and
0.12 to 0.64 within two cells of the wall, in line with the 0.4 to 0.6 noted
for `BoundedBrain`. The interior (`r < R/2`) stays at 0.005 to 0.08. The
projection of item 4 addresses this.

### Solvers

At `R / dx = 8`, `l = 1`, the NumPy and JAX solvers give the same frequency
error (-3.96% clamped, +1.81% slip).

## Limits

- Staircase surface, first-order accurate.
- Normals from a smoothed mask are approximate (within about 25 degrees of
  the radius on a sphere of radius 7.5 cells, mean cosine above 0.98).
- The displacement is not divergence-free near the walls.
- Slip with the conservative form is a zero-flux wall, not a traction-free
  wall (above).

## Open

- A traction-free slip wall (symmetric form with one-sided differences in the
  boundary cells). Estimated at one to two days with its validation on the
  same sphere modes.
