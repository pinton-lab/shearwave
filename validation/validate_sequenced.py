"""Validation of sequenced separable forces, f(x, t) = sum_k P[b_k](x) env_k(t).

1. Linearity: one run with K patterns against the sum of K single-pattern runs.
2. Agreement with ``aei.elastic.shear_forward_seq`` of the acoustoelastic-inversion
   project (PyTorch, double precision, CPU). Skipped when that repository or
   PyTorch is not available. The repository is only imported, never written.
3. Cost per step against K, for envelopes that do not overlap in time and for
   envelopes that are all active at once.

Usage: python validation/validate_sequenced.py [--aei /path/to/acoustoelastic-inversion]
"""

import argparse
import sys
import time

import numpy as np

from shearwave import shear_fdtd
from shearwave.solver import _HAS_JAX, shear_fdtd_jax

DX = 1e-3
RHO, MU, ETA, VEL_DAMP = 1000.0, 2000.0, 0.3, 0.01
DT = 0.3 * DX / (np.sqrt(MU / RHO) * np.sqrt(3.0))


def patterns(n_pat, shape, seed=1):
    rng = np.random.default_rng(seed)
    grid = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    stack = np.zeros((3, n_pat, *shape), np.float32)
    for k in range(n_pat):
        centre = [n / 2 + rng.uniform(-n / 6, n / 6) for n in shape]
        r2 = sum((g - c) ** 2 for g, c in zip(grid, centre))
        stack[:, k] = rng.uniform(-1, 1, 3)[:, None, None, None] * 1e3 * np.exp(-r2 / 8.0)
    return stack


def envelopes(n_pat, n_steps, *, overlap):
    env = np.zeros((n_pat, n_steps), np.float32)
    if overlap:
        env[:] = np.hanning(n_steps)[None] * np.linspace(0.5, 1.0, n_pat)[:, None]
        return env
    width = n_steps // (2 * n_pat)
    for k in range(n_pat):
        env[k, 2 * k * width : (2 * k + 1) * width] = np.hanning(width + 2)[1:-1]
    return env


def opts(env, **kw):
    base = {"env_t": env, "eta": ETA, "vel_damp": VEL_DAMP}
    return {**base, "poisson_tol": 1e-7, "poisson_max_iters": 3000, **kw}


def rel(a, b):
    return float(np.abs(np.asarray(a, np.float64) - b).max() / np.abs(b).max())


def linearity():
    shape, n_pat, n_steps = (48, 44, 40), 4, 300
    print(f"\n## 1. Linearity ({n_pat} patterns, grid {shape}, {n_steps} steps)\n")
    b = patterns(n_pat, shape)
    args = (RHO, MU, DX, DX, DX, DT, n_steps)
    print("| Envelopes | Solver | max difference from the sum of single runs, relative |")
    print("|---|---|---|")
    for overlap in (False, True):
        env = envelopes(n_pat, n_steps, overlap=overlap)
        u_sum = sum(
            shear_fdtd(b[0, k], b[1, k], b[2, k], *args, opts=opts(env[k]))[0].astype(np.float64)
            for k in range(n_pat)
        )
        label = "all active" if overlap else "one at a time"
        u_seq, _ = shear_fdtd(b[0], b[1], b[2], *args, opts=opts(env))
        print(f"| {label} | NumPy | {rel(u_seq, u_sum):.1e} |")
        if _HAS_JAX:
            u_jax, _ = shear_fdtd_jax(b[0], b[1], b[2], *args, opts=opts(env))
            print(f"| {label} | JAX | {rel(u_jax, u_sum):.1e} |")


def reference(aei_path):
    print("\n## 2. Agreement with aei.elastic.shear_forward_seq\n")
    try:
        import torch  # noqa: PLC0415

        sys.path.insert(0, aei_path)
        from aei.elastic import shear_forward_seq  # noqa: PLC0415
    except Exception as exc:
        print(f"Skipped ({type(exc).__name__}: {exc}).")
        return
    shape, n_pat, n_steps, frames = (40, 36, 32), 4, 240, [60, 120, 180, 240]
    b = patterns(n_pat, shape)
    env = envelopes(n_pat, n_steps, overlap=False)
    env[1, 20:80] = 0.5  # two patterns active together for a while
    b_stack = torch.tensor(np.moveaxis(b, 0, 1), dtype=torch.float64)  # (K, 3, nx, ny, nz)
    ref = shear_forward_seq(
        b_stack, torch.tensor(env, dtype=torch.float64), frames,
        rho=RHO, mu=MU, eta=ETA, dx=DX, dy=DX, dz=DX, dt=DT, vel_damp=VEL_DAMP,
    )  # fmt: skip
    ref = np.stack([np.moveaxis(f.numpy(), 0, -1) for f in ref])  # (F, nx, ny, nz, 3)
    args = (b[0], b[1], b[2], RHO, MU, DX, DX, DX, DT, n_steps)
    got = {}
    shear_fdtd(*args, opts=opts(env), callback=lambda it, u: got.update({it + 1: u.copy()}))
    print(f"Grid {shape}, {n_pat} patterns, {n_steps} steps, reference in double precision.\n")
    print("| Step | NumPy, relative max difference | JAX, relative max difference |")
    print("|---|---|---|")
    jax_frames = None
    if _HAS_JAX:
        _, _, jax_frames = shear_fdtd_jax(*args, opts=opts(env), frames=frames)
    for i, n in enumerate(frames):
        jax_txt = f"{rel(jax_frames[i], ref[i]):.1e}" if jax_frames is not None else "n/a"
        print(f"| {n} | {rel(got[n], ref[i]):.1e} | {jax_txt} |")


def cost():
    shape, n_steps = (96, 96, 96), 120
    print(f"\n## 3. Cost per step against K (grid {shape}, {n_steps} steps, one CPU thread)\n")
    print("| K | Envelopes | NumPy, ms per step | JAX on CPU, ms per step |")
    print("|---|---|---|---|")
    force = np.zeros(shape, np.float32)
    force[40:56, 40:56, 40:56] = 1e3
    for n_pat in (1, 4, 16):
        b = np.broadcast_to(force, (n_pat, *shape))
        for overlap in (False, True):
            if n_pat == 1 and overlap:
                continue
            env = envelopes(n_pat, n_steps, overlap=overlap)
            # projection "none": only the time loop is timed
            o = {"env_t": env, "eta": ETA, "vel_damp": VEL_DAMP, "n_threads": 1}
            args = (b, None, None, RHO, MU, DX, DX, DX, DT)
            t0 = time.perf_counter()
            shear_fdtd(*args, 2, opts={**o, "env_t": env[:, :2]})
            t_setup = time.perf_counter() - t0
            t0 = time.perf_counter()
            shear_fdtd(*args, n_steps, opts=o)
            t_np = (time.perf_counter() - t0 - t_setup) / (n_steps - 2) * 1e3
            t_jax = "n/a"
            if _HAS_JAX:
                oj = {**o, "projection": "none"}
                shear_fdtd_jax(*args, n_steps, opts=oj)  # compile
                t0 = time.perf_counter()
                shear_fdtd_jax(*args, n_steps, opts=oj)
                t_jax = f"{(time.perf_counter() - t0) / n_steps * 1e3:.1f}"
            label = "all active" if overlap else "one at a time"
            print(f"| {n_pat} | {label} | {t_np:.1f} | {t_jax} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aei", default="/celerina/gfp/mfs/acoustoelastic-inversion")
    parser.add_argument("--skip-cost", action="store_true")
    cli = parser.parse_args()
    linearity()
    reference(cli.aei)
    if not cli.skip_cost:
        cost()
