# ruff: noqa: E501
"""Timing of the JAX solver on a GPU (or on the CPU with JAX_PLATFORMS=cpu).

Grid of n^3 cells (default 200), 1350 steps, separable Gaussian push, single
precision. The force is projected once beforehand (timed separately, on the CPU
with NumPy and on the device with JAX) and the solver is called with
projection = "none", so that the table gives the time of the stepping. Each
configuration is run twice. Both calls include the compilation, because the
solver builds its step function at each call. The temperature of the card is
sampled once per second and the run stops above the limit.

On a shared card take the lock first, for example

    flock -n <lock file> env CUDA_VISIBLE_DEVICES=0 python validation/time_jax_gpu.py

Usage: python validation/time_jax_gpu.py [--n 200] [--steps 1350] [--max-temp 85] [--cases ...]
"""

import argparse
import os
import subprocess
import threading
import time

import numpy as np

DX = 0.5e-3
RHO, MU, ETA = 1000.0, 4000.0, 0.2
CASES = {
    "local, no viscosity": {},
    "local, eta": {"eta": ETA},
    "conservative, eta": {"eta": ETA, "mu_form": "conservative"},
    "symmetric, eta": {"eta": ETA, "mu_form": "symmetric"},
    "local, eta, absorbing layer": {"eta": ETA, "absorbing": {"thickness": 12}},
    "local, eta, double": {"eta": ETA, "precision": "double"},
}


class Thermometer:
    """Sample the temperature of the visible card with nvidia-smi."""

    def __init__(self, limit):
        self.limit, self.peak, self.stop = limit, 0, False
        self.index = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def read(self):
        """Return the temperature in degrees C, or 0 when it cannot be read."""
        query = [
            "nvidia-smi",
            "-i",
            self.index,
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader",
        ]
        try:
            out = subprocess.run(query, capture_output=True, text=True, check=True)  # noqa: S603
            return int(out.stdout.split()[0])
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            return 0

    def _loop(self):
        while not self.stop:
            self.peak = max(self.peak, self.read())
            if self.peak >= self.limit:
                print(f"Temperature {self.peak} C reached the limit, stopping.", flush=True)
                os._exit(3)
            time.sleep(1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--steps", type=int, default=1350)
    parser.add_argument("--max-temp", type=int, default=85)
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    parser.add_argument(
        "--gradient", action="store_true", help="also time a gradient with checkpoints"
    )
    cli = parser.parse_args()

    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    from shearwave.solver import (  # noqa: PLC0415
        project_vector_field,
        project_vector_field_jax,
        shear_fdtd_jax,
    )

    device = jax.devices()[0]
    on_gpu = device.platform == "gpu"
    thermo = Thermometer(cli.max_temp)
    if on_gpu:
        thermo.thread.start()
    n, n_steps = cli.n, cli.steps
    grid = np.meshgrid(*(np.arange(n) - (n - 1) / 2,) * 3, indexing="ij")
    push = (
        1e3 * np.exp(-(grid[0] ** 2 + grid[1] ** 2) / (2 * 4.0**2) - grid[2] ** 2 / (2 * 12.0**2))
    ).astype(np.float32)
    dt = 0.4 * DX / (np.sqrt(MU / RHO) * np.sqrt(3.0))
    env = (np.arange(n_steps) * dt < 1e-3).astype(np.float32)
    print(f"Device: {device}, grid {n}^3, {n_steps} steps, start temperature {thermo.read()} C\n")
    zero = np.zeros_like(push)
    start = time.perf_counter()
    projected = project_vector_field(zero, zero, push.copy(), DX, DX, DX, 1e-5, 200, n_threads=8)
    t_numpy = time.perf_counter() - start
    t_jax = []
    for _ in range(2):
        start = time.perf_counter()
        out = project_vector_field_jax(zero, zero, push, DX, DX, DX, 1e-5, 200)
        out[2].block_until_ready()
        t_jax.append(time.perf_counter() - start)
    diff = float(np.abs(np.asarray(out[2]) - projected[2]).max() / np.abs(projected[2]).max())
    print(
        f"Projection of the force (tolerance 1e-5, at most 200 iterations): NumPy on the CPU, 8 threads, {t_numpy:.1f} s. JAX on the device, first call {t_jax[0]:.1f} s, second call {t_jax[1]:.1f} s. Largest difference {diff:.1e} of the peak.\n"
    )
    force = [jnp.asarray(a) for a in projected]
    print(
        "| Configuration | First call (s) | Second call (s) | ms per step | Million cell updates per second | Peak displacement (um) |"
    )
    print("|---|---|---|---|---|---|")
    for name in cli.cases:
        case = CASES[name]
        if case.get("precision") == "double" and not jax.config.jax_enable_x64:
            print(f"| {name} | skipped, needs JAX_ENABLE_X64=1 | | | | |")
            continue
        times = []
        for _ in range(2):
            opts = {"env_t": env, "projection": "none", **case}
            start = time.perf_counter()
            u, _ = shear_fdtd_jax(
                *force, RHO, MU, DX, DX, DX, dt, n_steps, opts=opts, return_device=True
            )
            u.block_until_ready()
            times.append(time.perf_counter() - start)
        peak = float(jnp.abs(u).max()) * 1e6
        rate = n**3 * n_steps / times[1] / 1e6
        print(
            f"| {name} | {times[0]:.1f} | {times[1]:.1f} | {1e3 * times[1] / n_steps:.2f} | {rate:.0f} | {peak:.3f} |",
            flush=True,
        )
        del u

    if cli.gradient:

        def loss(mu):
            opts = {"env_t": env, "eta": ETA, "mu_form": "conservative", "checkpoint_every": 50}
            opts["projection"] = "none"
            u, _ = shear_fdtd_jax(
                *force, RHO, mu, DX, DX, DX, dt, n_steps, opts=opts, snapshot_stride=50
            )[:2]
            return jnp.sum(u**2) * 1e12

        mu0 = jnp.full((n, n, n), MU, jnp.float32)
        grad = jax.jit(jax.grad(loss))
        times = []
        for _ in range(2):
            start = time.perf_counter()
            grad(mu0).block_until_ready()
            times.append(time.perf_counter() - start)
        print(
            f"\nGradient with respect to mu (conservative, eta, checkpoints every 50 steps): first call {times[0]:.1f} s, second call {times[1]:.1f} s."
        )
    thermo.stop = True
    if on_gpu:
        print(f"\nPeak temperature {thermo.peak} C.")


if __name__ == "__main__":
    main()
