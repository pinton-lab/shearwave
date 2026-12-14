# ruff: noqa: E501
"""Single and double precision in the time stepping and in the projection.

Box of 64^3 cells (0.5 mm), shear speed 2 m/s, eta = 0.2 Pa s, Gaussian push of
1 ms. The double-precision run is the reference.

Part 3 (JAX gradient against a central difference) needs 64-bit JAX for the
double column: run with JAX_ENABLE_X64=1.

Usage: JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python validation/validate_precision.py [--threads 4]
"""

import argparse
import time

import numpy as np

from shearwave import shear_fdtd
from shearwave.solver import divergence_center, project_vector_field

N = 64
DX = 0.5e-3
RHO, MU, ETA = 1000.0, 4000.0, 0.2
DT = 0.4 * DX / (np.sqrt(MU / RHO) * np.sqrt(3.0))


def push():
    grid = np.meshgrid(*(np.arange(N) * DX,) * 3, indexing="ij")
    c = (N // 2 + 3) * DX, (N // 2 - 2) * DX, N // 2 * DX
    r2 = (grid[0] - c[0]) ** 2 + (grid[1] - c[1]) ** 2
    return 1e3 * np.exp(-r2 / (2 * 1.5e-3**2) - (grid[2] - c[2]) ** 2 / (2 * 4e-3**2))


def run(n_steps, threads, **opts):
    env = (np.arange(n_steps) * DT < 1e-3).astype(np.float32)
    opts = {"env_t": env, "eta": ETA, "n_threads": threads, **opts}
    start = time.perf_counter()
    u = shear_fdtd(None, None, push(), RHO, MU, DX, DX, DX, DT, n_steps, opts)[0]
    return u, 1e3 * (time.perf_counter() - start) / n_steps


def stepping_table(threads):
    print(
        "| Steps | Stepping | Projection | Difference from double (max, relative to the peak) | ms per step |"
    )
    print("|---|---|---|---|---|")
    configs = [("single", "single", {}), ("single", "double", {"projection_precision": "double"})]
    for n_steps in (250, 1000, 4000):
        ref, ms_ref = run(n_steps, threads, precision="double")
        for stepping, projection, kw in configs:
            u, ms = run(n_steps, threads, **kw)
            diff = np.abs(u - ref).max() / np.abs(ref).max()
            print(f"| {n_steps} | {stepping} | {projection} | {diff:.1e} | {ms:.1f} |", flush=True)
        print(f"| {n_steps} | double | double | | {ms_ref:.1f} |", flush=True)


def projection_table():
    print("\n| Projection | Poisson tolerance | div(P f) dx / abs(f), interior |")
    print("|---|---|---|")
    f = push()
    zero = np.zeros_like(f)
    inner = (slice(2, -2),) * 3
    for dtype, label in ((np.float32, "single"), (np.float64, "double")):
        for tol in (1e-5, 1e-8, 1e-12):
            p = project_vector_field(
                zero.astype(dtype),
                zero.astype(dtype),
                f.astype(dtype),
                DX,
                DX,
                DX,
                tol,
                4000,
                dtype=dtype,
            )
            div = divergence_center(*[a.astype(np.float64) for a in p], DX, DX, DX)[inner]
            print(
                f"| {label} | {tol:g} | {np.linalg.norm(div) * DX / np.linalg.norm(f):.1e} |",
                flush=True,
            )


def gradient_table():
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    from shearwave.solver import shear_fdtd_jax  # noqa: PLC0415

    n = 24
    rng = np.random.default_rng(0)
    grid = np.meshgrid(*(np.arange(n) - 11.5,) * 3, indexing="ij")
    force = 1e3 * np.exp(-(grid[0] ** 2 + grid[1] ** 2 + grid[2] ** 2) / 8.0)
    weight = rng.standard_normal((n, n, n, 3))
    direction = 40.0 * rng.standard_normal((n, n, n))
    mu_np = MU * (1.0 + 0.2 * rng.random((n, n, n)))
    region = (grid[0] > 2) & (grid[0] < 8)
    n_steps = 60
    env = (np.arange(n_steps) < 15).astype(np.float32)
    precisions = ["single"] + (["double"] if jax.config.jax_enable_x64 else [])
    losses = {
        "random weights on u": lambda u, dtype: jnp.sum(jnp.asarray(weight, dtype) * u) * 1e9,
        "energy of u in a slab": lambda u, dtype: (
            jnp.sum(u**2 * jnp.asarray(region[..., None], dtype)) * 1e16
        ),
    }
    print(
        "\n| Loss | Precision | Relative step of the difference | JAX gradient against the central difference (relative error) |"
    )
    print("|---|---|---|---|")
    grads = {}
    for name, functional in losses.items():
        for precision in precisions:
            dtype = np.float32 if precision == "single" else np.float64

            def loss(mu, precision=precision, dtype=dtype, functional=functional):
                opts = {"env_t": env, "eta": ETA, "precision": precision, "mu_form": "conservative"}
                u, _ = shear_fdtd_jax(
                    None,
                    None,
                    force.astype(dtype),
                    RHO,
                    mu,
                    DX,
                    DX,
                    DX,
                    0.8 * DT,
                    n_steps,
                    opts=opts,
                )
                return functional(u, dtype)

            mu0 = jnp.asarray(mu_np, dtype)
            d = jnp.asarray(direction, dtype)
            grads[name, precision] = np.asarray(jax.grad(loss)(mu0), np.float64)
            exact = float(np.vdot(grads[name, precision], direction))
            for eps in (1.0, 1e-1, 1e-2, 1e-3):
                fd = float(loss(mu0 + eps * d) - loss(mu0 - eps * d)) / (2 * eps)
                print(
                    f"| {name} | {precision} | {eps * 40 / MU:.0e} | {abs(fd / exact - 1):.1e} |",
                    flush=True,
                )
    if len(precisions) > 1:
        print(
            "\n| Loss | Single-precision gradient against the double-precision gradient (relative, L2) |"
        )
        print("|---|---|")
        for name in losses:
            a, b = grads[name, "single"], grads[name, "double"]
            print(f"| {name} | {np.linalg.norm(a - b) / np.linalg.norm(b):.1e} |")
    if len(precisions) == 1:
        print("\nThe double column needs JAX_ENABLE_X64=1.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--part", type=int, nargs="+", default=[1, 2, 3])
    cli = parser.parse_args()
    if 1 in cli.part:
        stepping_table(cli.threads)
    if 2 in cli.part:
        projection_table()
    if 3 in cli.part:
        gradient_table()


if __name__ == "__main__":
    main()
