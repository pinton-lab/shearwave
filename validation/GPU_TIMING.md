# Timing of the JAX solver on a GPU

Item 6c of the physics plan. `validation/time_jax_gpu.py`, grid of 200^3
cells, 1350 steps, separable push, on one NVIDIA RTX A6000 (shared card,
run under its lock on 14 Dec 2026). The force is projected beforehand and
the solver is called with `projection = "none"`, so the table gives the
time of the stepping. Each call includes the compilation of the step
function (the second of two calls is given).

| Configuration | Time for 1350 steps (s) | ms per step | Million cell updates per second |
|---|---|---|---|
| local, no viscosity | 3.2 | 2.38 | 3364 |
| local, eta | 4.3 | 3.19 | 2506 |
| local, eta, absorbing layer | 4.9 | 3.61 | 2216 |
| conservative, eta | 8.2 | 6.10 | 1312 |
| symmetric, eta | 14.8 | 10.99 | 728 |
| local, eta, double precision | 12.6 | 9.35 | 856 |

Double precision was timed in a separate run with 64-bit JAX, in which the
single-precision "local, eta" case took 3.29 ms per step.

## Projection of the force

| Method | Time (s) |
|---|---|
| NumPy on the CPU, 1 thread | 36.8 |
| NumPy on the CPU, 8 threads | 8.0 |
| JAX on the GPU (second call) | 0.4 |

Tolerance 1e-5, at most 200 iterations. The JAX and NumPy results differ
by 3.7e-6 of the peak.

**The default `projection = "numpy"` of the JAX solver runs on one CPU
thread and takes 37 s at this size, about ten times the stepping.** With
the default, a call took 40 to 53 s in total. On a GPU use
`opts["projection"] = "jax"`, or project once and pass
`projection = "none"`.

## Gradient

Gradient with respect to `mu` (conservative form, viscosity, checkpoints
every 50 steps, jitted): 25.5 s for the second call, forward and backward
pass together. This is about three times the forward run of the same
configuration (8.2 s).

## NumPy solver on the CPU, same grid

| Configuration | 1 thread (ms per step) | 8 threads | GPU |
|---|---|---|---|
| local, eta | 328 | 49 | 3.19 |
| conservative, eta | 1009 | 150 | 6.10 |
| symmetric, eta | 2841 | 583 | 10.99 |

Measured over 60 steps. The GPU is 15 times faster than 8 CPU threads for
the local form, 25 times for the conservative form and 53 times for the
symmetric form. The face forms of the NumPy solver are 3 and 9 to 12 times
slower than the local form, which has an optimized slab update.

## Temperature

The card went from 43 C to 82 C during the first series (about 5 minutes
of load) and reached 85 C in the second, where the script stopped itself
before the gradient timing (limit set to 85 C, below the 88 C of the lab
rule). The gradient time above is from the first series. Runs of more than
a few minutes on this card need pauses or a lower load.

## Not timed

`incompressible = "acc"` and domain masks on the GPU.
