# Fluid regions

Item 5 of the physics plan. No new solver code. A fluid region is a set of
cells with `mu = 0`, run with `mu_form = "conservative"` or `"symmetric"` and
`incompressible = "acc"`. The harmonic face average gives a zero coefficient
on all faces of a fluid cell, so no shear stress crosses the interface, and
the pressure of the projection transmits the normal stress.

`python validation/validate_fluid_layer.py` (CPU, about 30 minutes).

## 1. Shear decoupling: solid sphere in a fluid shell

A solid sphere (radius 10 mm, `c_s = 2 m/s`) inside a fluid shell of 1 to 3
cells and a clamped wall. An inviscid fluid applies no shear traction, so
the torsional modes must have the traction-free frequencies
`(l - 1) j_l(kR) - kR j_(l+1)(kR) = 0`. The run starts from the projected
analytic mode and lasts 8 periods. "C" is the content of the displacement
at the grid Nyquist wavenumber (norm of the second difference over four
times the norm, 1 for a pure odd-even mode).

| l | Form | Shell (cells) | R / dx | k R measured | traction-free | error | zero-flux | error | peak fluid displacement / initial peak | same, last period | C fluid | C solid | discrete div | CG iterations per step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | conservative | 1 | 12 | 5.7407 | 5.7635 | -0.40% | 5.9404 | -3.36% | 12.34 | 10.68 | 0.557 | 0.149 | 1.8e-04 | 14.9 |
| 1 | conservative | 2 | 12 | 5.8649 | 5.7635 | +1.76% | 5.9404 | -1.27% | 7.97 | 5.89 | 0.392 | 0.033 | 9.2e-05 | 14.0 |
| 1 | conservative | 2 | 16 | 5.8920 | 5.7635 | +2.23% | 5.9404 | -0.81% | 7.56 | 7.23 | 0.304 | 0.018 | 1.1e-04 | 14.4 |
| 1 | conservative | 3 | 12 | 5.8738 | 5.7635 | +1.92% | 5.9404 | -1.12% | 8.78 | 6.72 | 0.471 | 0.032 | 9.0e-05 | 13.3 |
| 1 | symmetric | 1 | 12 | 5.7047 | 5.7635 | -1.02% | 5.9404 | -3.97% | 15.72 | 7.93 | 0.447 | 0.099 | 2.7e-04 | 15.0 |
| 1 | symmetric | 2 | 12 | 5.7093 | 5.7635 | -0.94% | 5.9404 | -3.89% | 5.81 | 5.23 | 0.426 | 0.045 | 2.0e-04 | 14.1 |
| 1 | symmetric | 2 | 16 | 5.7430 | 5.7635 | -0.35% | 5.9404 | -3.32% | 4.77 | 3.64 | 0.221 | 0.029 | 6.7e-04 | 14.5 |
| 1 | symmetric | 3 | 12 | 5.7130 | 5.7635 | -0.88% | 5.9404 | -3.83% | 5.96 | 4.70 | 0.324 | 0.041 | 1.8e-04 | 13.4 |
| 2 | conservative | 1 | 12 | 3.1921 | 2.5011 | +27.62% | 3.3421 | -4.49% | 15.93 | 13.02 | 0.484 | 0.012 | 2.5e-04 | 15.4 |
| 2 | conservative | 2 | 12 | 3.2432 | 2.5011 | +29.67% | 3.3421 | -2.96% | 8.78 | 7.18 | 0.493 | 0.012 | 3.7e-04 | 15.0 |
| 2 | conservative | 2 | 16 | 3.2590 | 2.5011 | +30.30% | 3.3421 | -2.49% | 10.96 | 9.78 | 0.534 | 0.010 | 1.0e-03 | 15.2 |
| 2 | conservative | 3 | 12 | 3.2473 | 2.5011 | +29.84% | 3.3421 | -2.83% | 7.66 | 7.07 | 0.653 | 0.011 | 4.1e-04 | 13.9 |
| 2 | symmetric | 1 | 12 | 2.5143 | 2.5011 | +0.52% | 3.3421 | -24.77% | 13.10 | 13.05 | 0.465 | 0.020 | 7.4e-04 | 15.5 |
| 2 | symmetric | 2 | 12 | 2.5528 | 2.5011 | +2.07% | 3.3421 | -23.62% | 9.04 | 8.85 | 0.621 | 0.009 | 2.8e-04 | 15.0 |
| 2 | symmetric | 2 | 16 | 2.5330 | 2.5011 | +1.28% | 3.3421 | -24.21% | 12.93 | 12.38 | 0.600 | 0.006 | 5.9e-04 | 15.2 |
| 2 | symmetric | 3 | 12 | 2.5552 | 2.5011 | +2.16% | 3.3421 | -23.55% | 9.30 | 8.49 | 0.661 | 0.009 | 2.6e-04 | 14.1 |

- **The fluid shell behaves as the slip wall of item 3.** With the
  conservative form the frequencies are those of the zero-flux wall (+2%
  for `l = 1`, +30% for `l = 2` against the traction-free values). With the
  symmetric form they are within about 1% (`l = 1`) and 2% (`l = 2`) of the
  traction-free values, and within 0.4% and 1.3% at `R / dx = 16`. For
  comparison, the slip wall of item 3 gave +2.8% and +32% (conservative),
  +0.5% and +4.7% (symmetric) at `R / dx = 12`.
- The thickness of the shell (1 to 3 cells) changes the frequency by about
  2% or less. A one-cell layer works in this test.
- The displacement stays discretely divergence-free (1e-3 or below).

## 2. Normal stress: plane fluid layer in a box

A clamped box of 49 x 49 x 65 cells (0.5 mm) divided by a fluid layer. A
Gaussian push normal to the layer acts 6 mm below it for 1 ms. The vertical
displacement 4 mm above the layer is compared with the same box without the
layer, over 12 ms.

| Layer (cells) | Scheme | eta in the fluid (Pa s) | peak u_z beyond the layer / no layer | waveform difference beyond the layer | C in the fluid at 3, 6, 9, 12 ms | C in the solid at 12 ms | peak fluid / peak overall at 12 ms |
|---|---|---|---|---|---|---|---|
| 1 | acc | 0.0 | 0.631 | 31.9% | 0.023, 0.053, 0.179, 0.070 | 0.013 | 1.00 |
| 1 | acc | 0.02 | 0.635 | 30.9% | 0.018, 0.049, 0.180, 0.090 | 0.013 | 1.00 |
| 2 | acc | 0.0 | 0.861 | 27.5% | 0.033, 0.032, 0.196, 0.071 | 0.015 | 1.00 |
| 2 | acc | 0.02 | 0.783 | 26.4% | 0.025, 0.028, 0.178, 0.075 | 0.014 | 1.00 |
| 3 | acc | 0.0 | 0.790 | 31.6% | 0.075, 0.181, 0.219, 0.140 | 0.015 | 1.00 |
| 3 | acc | 0.02 | 0.744 | 31.9% | 0.069, 0.185, 0.186, 0.127 | 0.014 | 1.00 |
| 4 | acc | 0.0 | 0.833 | 33.9% | 0.046, 0.090, 0.205, 0.131 | 0.016 | 1.00 |
| 4 | acc | 0.02 | 0.761 | 35.7% | 0.038, 0.091, 0.184, 0.124 | 0.015 | 1.00 |
| 3 | acc | 0.2 | 0.577 | 41.6% | 0.046, 0.197, 0.100, 0.058 | 0.013 | 1.00 |
| 3 | force | 0.0 | 0.504 | 114.6% | 0.106, 0.106, 0.106, 0.106 | 0.005 | 1.00 |

- With `"acc"` the push crosses the layer. The peak displacement beyond it
  is 0.63 to 0.86 of the value without the layer, and the waveform differs
  by about 30%, which is expected because the shear coupling is removed.
- With `"force"` the two sides are not coupled at all by the solver. The
  0.50 in the table is the projected force itself, which extends beyond the
  layer, and the waveform differs by 115%. Fluid regions need `"acc"`.

## 3. Odd-even modes and the motion of the fluid

This is the risk named in the plan, and it is present.

- **The displacement in the fluid has a large odd-even content.** C is 0.2
  to 0.66 in the fluid shell and 0.02 to 0.2 in the plane layer, against
  0.01 to 0.05 in the solid (0.10 to 0.15 for `l = 1` with a one-cell
  shell). A fluid cell has no stiffness, and the
  central-difference divergence does not see an odd-even pattern, so
  nothing restrains it.
- **It did not grow and did not reach the solid.** In the shell the peak
  displacement of the fluid is 5 to 16 times that of the solid and is not
  larger in the last period than before. The frequencies of the solid and
  its C are not affected.
- A viscosity in the fluid has a small effect:

| eta in the fluid (Pa s) | k R measured (l = 1, symmetric, shell 2, first resolution) | error | peak fluid displacement / initial peak | C fluid |
|---|---|---|---|---|
| 0.0 | 5.7093 | -0.94% | 5.81 | 0.426 |
| 0.02 | 5.7165 | -0.81% | 4.45 | 0.420 |
| 0.2 | 5.7514 | -0.21% | 3.59 | 0.349 |

  In the plane layer 0.02 Pa s changes nothing and 0.2 Pa s halves C at the
  end of the run, but also lowers the transmitted peak from 0.79 to 0.58.
  The explicit scheme limits the viscosity (2 Pa s was unstable here).
- **The initial displacement must be divergence-free.** A first version of
  part 1 started from the analytic mode cut at the surface, whose discrete
  divergence is 9% of its norm. The divergent part stays in place and loads
  the fluid constantly, and the fluid displacement grew linearly to 100 to
  600 times that of the solid in 8 periods. Projecting the initial field
  with `DomainProjector` removed this.

## Recommendations

- Use `mu = 0` with `mu_form = "symmetric"` and `incompressible = "acc"`.
  The conservative form has the zero-flux error of the slip wall on curved
  interfaces.
- Exclude the fluid cells from strain metrics, and the solid cells next to
  them if a central difference is used across the interface.
- Project `initial_u` before a run with `"acc"`.
- Not tested: a fluid region much thicker than a few cells (a ventricle),
  free motion of the fluid over long records, and the JAX solver.
