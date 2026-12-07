# Absorbing layer for `shear_fdtd` and `shear_fdtd_jax`

Branch `feat/absorbing-boundary` (from `main` cfa8e27). Not pushed, not merged.

## Summary

- The layer is opt-in through `opts["absorbing"]`. Defaults are unchanged, and with the layer off both solvers are bit-identical to `main`.
- A graded damping layer alone, which is what the request proposed, does not help for this kind of push. In the validation below it is no better than clamped walls in a box of the same size. The push lasts 3.6 ms, so the motion near the walls is slow, and a damping ramp then acts like a wall that is closer than the real one.
- The layer therefore also stretches the grid. The cell width grows from `dX` at the inner edge to `stretch * dX` at the wall, and the Laplacians of the update use the graded spacing. The clamped wall is then physically farther away. This is the real coordinate stretch of a perfectly matched layer, without its auxiliary fields. Mild damping on top improves it further.
- With the default 20-voxel layer a 100-voxel box (30 mm) has a von Mises strain error of 0.17 % in the central 60 voxels, against 1.19 % for a clamped 100-voxel box and 0.24 % for a clamped 120-voxel box.

## API

```python
opts["absorbing"] = None  # off (default)
opts["absorbing"] = True  # defaults
opts["absorbing"] = 20  # thickness in voxels
opts["absorbing"] = {
    "thickness": 20,  # int or (tx, ty, tz)
    # faces: a list, or a dict of booleans; the other faces stay clamped
    "faces": ["x-", "x+", "y-", "y+", "z-", "z+"],
    "profile": "quadratic",  # "linear", "quadratic", "cubic", "cosine" or an exponent
    "stretch": 6.0,  # cell width at the wall / grid spacing; 1 = damping only
    "reflection": 0.2,  # damping strength; 1 = no damping
    "sigma_max": None,  # damping strength in 1/s, overrides reflection
    "c_ref": None,  # shear speed for reflection; default sqrt(mean(mu / rho))
}
```

`reflection` is the amplitude a plane wave of speed `c_ref` keeps after crossing the layer twice at normal incidence, so `sigma_max = c_ref * ln(1 / reflection) / sum(ramp * cell width)`.

Each step the solvers apply `u_next = u_curr + keep * (u_next - u_curr)` with `keep = (1 - vel_damp) * exp(-sigma * dT)`. This is stable for any `sigma`. The walls stay clamped.

`shearwave.absorbing_layer(shape, spacing, dT, c_ref, absorbing, vel_damp)` returns `keep` (the 3-D factor), `widths` (cell widths along each axis) and `interior` (slices selecting the voxels outside the layer).

Things to know when using it.

- The displacement inside the layer is on the stretched grid. Crop with `interior` before computing strain with the grid spacing.
- Keep the body force out of the layer. The force projection is unchanged. It still runs on the index grid of the box, with the potential set to zero on the walls.
- `reproject_every` is refused when `stretch > 1` (NumPy solver), because the displacement projection assumes the regular grid.
- JAX: the layer is differentiable. With the default strength, `sigma` scales with `sqrt(mean(mu / rho))`, so it depends on `mu` and `rho`. Pass `c_ref` or `sigma_max` to remove that dependence.

## Validation

`validation/validate_absorbing.py` (runs) and `validation/plot_absorbing.py` (figures). Outputs go to `validation/absorbing_run/`, which is not tracked.

Setup: `mu` 4580 Pa, `rho` 1000 kg/m³ (2.14 m/s), `eta` 0.5 Pa s, `dx` 0.3 mm, `dt` 4 µs, 1350 steps (5.4 ms). The force is a Gaussian axial push (1/e half-widths 4 mm axial and 1.5 mm lateral), on for 900 steps and off for 450. Each box projects its own force. The reference is a clamped 300-voxel box (90 mm). All boxes are concentric. Errors are relative L2 norms over the central 60 voxels (18 mm, minus 2 voxels at the rim) and over 18 frames taken every 0.3 ms. The layer is outside those 60 voxels, so a layer of `t` voxels means a box of `60 + 2 t` voxels.

Errors in percent. "last frame" is the frame at 5.4 ms, which is the worst frame in every run.

| Box (voxels) | Case | Displacement | von Mises, all frames | von Mises, last frame | Time-RMS von Mises |
|---|---|---|---|---|---|
| 60 | clamped | 28.60 | 19.48 | 66.67 | 16.53 |
| 80 | clamped | 7.79 | 3.74 | 11.50 | 2.71 |
| 80 | 10 voxels, damping only | 8.60 | 3.81 | 12.36 | 2.80 |
| 80 | 10 voxels, stretching only | 1.55 | 0.81 | 3.64 | 0.48 |
| 80 | **10 voxels, default** | 0.74 | 0.88 | 3.45 | 0.51 |
| 100 | clamped | 1.37 | 1.19 | 4.46 | 0.74 |
| 100 | 20 voxels, damping only | 2.69 | 1.46 | 4.80 | 0.99 |
| 100 | 20 voxels, stretching only | 1.07 | 0.34 | 0.96 | 0.28 |
| 100 | **20 voxels, default** | 0.55 | 0.17 | 0.55 | 0.13 |
| 120 | clamped | 0.14 | 0.24 | 1.21 | 0.13 |
| 120 | 30 voxels, damping only | 0.98 | 0.60 | 2.22 | 0.39 |
| 120 | 30 voxels, stretching only | 0.67 | 0.23 | 0.68 | 0.18 |
| 120 | **30 voxels, default** | 0.47 | 0.14 | 0.37 | 0.12 |

"Damping only" is `stretch=1` with the default `reflection`. "Stretching only" is `reflection=1`.

Reading of the table.

- Reflection as a function of thickness (default layer, von Mises over all frames): 0.88 % at 10 voxels, 0.17 % at 20 and 0.14 % at 30. The 30-voxel value is close to the accuracy of the comparison itself. The clamped 120-voxel box differs from the reference by 0.24 %, and the layer leaves a displacement error of about 0.5 % that does not fall with thickness.
- Against clamped walls in the same box, the default layer lowers the strain error 4 times at 80 voxels and 7 times at 100.
- In terms of box size, 80 voxels with a 10-voxel layer is a little better than 100 voxels clamped, and 100 voxels with a 20-voxel layer is better than 120 voxels clamped. That is a volume saving of about 1.7 to 2 times at equal error, not the factor of 8 that halving the box side would give. Whether a 30 mm box can replace the 60 mm box depends on the error that the application accepts, and this test does not settle it for the thalamus case.
- In the clamped 60-voxel box the time-RMS strain within 3.9 mm of the rim is up to 2.3 times the reference, which matches the 2 to 4 times seen in the thalamus case.

Sensitivity at 20 voxels in a 100-voxel box (von Mises, all frames, percent).

| Option | Values and error |
|---|---|
| `stretch` | 1: 1.46, 2: 0.84, 4: 0.25, 6: 0.17, 8: 0.24, 16: 0.45 |
| `reflection` | 1: 0.34, 0.5: 0.24, 0.2: 0.17, 0.05: 0.25, 0.01: 0.41, 0.001: 0.63 |
| `profile` | linear 0.30, quadratic 0.17, cubic 0.14, cosine 0.26 |
| `faces` | layer on the x faces only: 0.61 |

A separate test (`tests/test_absorbing.py::test_layer_removes_the_wall_reflection`) sends a short travelling pulse (about 10 voxels long) at the wall. The default 20-voxel layer leaves 1.3 % of the pulse energy norm as error, against 23 % for clamped walls in the same box and about 6 % for damping alone. Large stretch factors reflect short wavelengths, because the graded cells no longer resolve them. For pulses shorter than about 10 voxels use `stretch` 4 or less.

Other checks.

- Layer off: NumPy and JAX results are bit-identical to `main` in seven configurations (separable and time-dependent force, heterogeneous media, viscosity, `vel_damp`, initial conditions, `reproject_every`, threads, snapshots).
- NumPy and JAX agree to 2e-6 (displacement) with the layer on. The result does not depend on the thread count or slab size.
- Gradients (JAX): reverse mode against forward mode (dot-product test) for `bx`, `by`, `mu`, `rho`, `eta`, `env_t` and `initial_v`, with and without `c_ref` and with `checkpoint_every`. Finite differences for `bx`, `mu`, `rho`, `eta`, `env_t` and `initial_v`. Gradient with respect to `sigma_max`. All pass with the tolerances of the existing gradient tests.
- Stability: 20,000 steps in a 48-voxel box with a 12-voxel layer stay bounded with `eta` 0.5 and with `eta` 0, and with `stretch` 16 and no damping.
- `tests/test_absorbing.py` has 44 tests.

## Cost

Time per step in a 100-voxel box, measured as the difference between runs of 260 and 60 steps, best of four. The machine was shared (load about 15), so the ratios are more reliable than the absolute times.

| Solver | Layer off | Damping only | Default layer |
|---|---|---|---|
| NumPy, `eta` 0.5, 1 thread | 44.5 ms | 51.8 ms (+16 %) | 61.0 ms (+37 %) |
| NumPy, `eta` 0.5, 8 threads | 8.8 ms | 10.4 ms (+17 %) | 12.1 ms (+37 %) |
| NumPy, `eta` 0, 1 thread | 25.6 ms | 33.2 ms (+30 %) | 40.4 ms (+58 %) |
| NumPy, `eta` 0, 8 threads | 5.2 ms | 6.6 ms (+29 %) | 8.0 ms (+55 %) |
| JAX on CPU, `eta` 0.5 | 6.8 ms | 7.4 ms (+9 %) | 9.6 ms (+41 %) |

The JAX solver was not timed on a GPU, because both cards were in use by other jobs. All runs here used the CPU.

The cost is per voxel of the whole box, so it has to be weighed against the smaller box. A 100-voxel box with the default layer costs 1.37 times a clamped 100-voxel box and 0.79 times a clamped 120-voxel box, for a lower error than either.

Memory.

- NumPy: no measurable overhead (peak 169.3 MB against 169.2 MB at 100 voxels). The layer stores one 1-D and five plane-sized coefficient arrays.
- JAX: one scalar field, `nx * ny * nz * 4` bytes (4 MB at 100 voxels), which is one third of one displacement field. Reverse-mode differentiation stores nothing extra per step.

## Not done

- No perfectly matched layer. The stretched layer was enough to reach the accuracy of the comparison, and a PML would add 12 auxiliary fields.
- The projection is not adapted to the stretched grid. The irrotational correction of the force that extends into the layer is applied as computed on the regular grid.
- Not tested on the thalamus case or with heterogeneous `mu` inside the layer.
