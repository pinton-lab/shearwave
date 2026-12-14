"""Projection on a masked domain and projection of the acceleration.

A sphere of radius 10 mm (shear speed 2 m/s) is pushed for 1 ms by a Gaussian
force along z, placed off centre. The run lasts 12 ms, so the shear wave
reaches the wall and returns. Two schemes are compared:

    incompressible = "force"   the force is projected once
    incompressible = "acc"     the acceleration of each step is projected

"div" is the norm of the trace of the strain divided by the norm of the
strain, as in validate_sphere_modes.py. It is given at 2.5 ms, before the wave
reaches the wall, and at the end of the run. "discrete div" is the norm of the
divergence operator of the projector applied to u, times dx, over the norm of u.

Usage: python validation/validate_domain_projection.py [--res 12 16 24]
"""

# ruff: noqa: E501
import argparse
import time

import numpy as np

from shearwave import DomainProjector, compute_strain_tensor, shear_fdtd

RADIUS = 10e-3
RHO, MU, ETA = 1000.0, 4000.0, 0.5
CS = np.sqrt(MU / RHO)
T_END, T_PUSH, T_EARLY = 12e-3, 1e-3, 2.5e-3


def setup(res, *, inclusion=False, radius=RADIUS):
    dx = radius / res
    n = 2 * res + 5
    axis = (np.arange(n) - (n - 1) / 2) * dx
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2)
    omega = r <= radius
    push = np.exp(-((x - 2e-3) ** 2 + (y + 1e-3) ** 2) / (2 * 1.5e-3**2) - z**2 / (2 * 3e-3**2))
    mu = np.full((n, n, n), MU, np.float32)
    if inclusion:
        mu[(x + 3e-3) ** 2 + y**2 + (z - 2e-3) ** 2 <= 3e-3**2] = 4 * MU
    return dx, n, r, omega, (1e3 * push).astype(np.float32), mu


def run(
    res, bc, mode, *, inclusion=False, remove_normal=True, tol=1e-8, radius=RADIUS, t_end=T_END
):
    dx, n, r, omega, push, mu = setup(res, inclusion=inclusion, radius=radius)
    dt = 0.4 * dx / (np.sqrt(mu.max() / RHO) * np.sqrt(3.0))
    n_steps = int(np.ceil(t_end / dt))
    env = (np.arange(n_steps) * dt < T_PUSH).astype(np.float32)
    stats = {}
    opts = {"env_t": env, "eta": ETA, "domain": omega, "domain_bc": bc, "incompressible": mode}
    opts.update(slip_normal_removal=remove_normal, projection_stats=stats, projection_tol=tol)
    early = {}
    i_early = round(T_EARLY / dt)

    def keep(it, u):
        if it == i_early:
            early["u"] = u.astype(np.float64)

    start = time.perf_counter()
    u = shear_fdtd(None, None, push, RHO, mu, dx, dx, dx, dt, n_steps, opts, keep)[0]
    u = u.astype(np.float64)
    seconds = time.perf_counter() - start

    strain_domain = omega if bc == "slip" else None

    def ratios(field):
        eps = compute_strain_tensor(*np.moveaxis(field, -1, 0), dx, dx, dx, strain_domain)
        trace = eps[..., :3].sum(axis=-1)
        full = np.sqrt((eps[..., :3] ** 2).sum(-1) + 0.5 * (eps[..., 3:] ** 2).sum(-1))
        regions = (omega, omega & (r > radius - 2 * dx), r < 0.5 * radius)
        return [float(np.sqrt((trace[m] ** 2).sum() / (full[m] ** 2).sum())) for m in regions]

    div_all, div_wall, div_core = ratios(u)
    proj = DomainProjector((n, n, n), (dx, dx, dx), omega)
    return {
        "u": u,
        "u_early": early["u"],
        "near_push": r < 5e-3,
        "div_early": ratios(early["u"])[0],
        "div_all": div_all,
        "div_wall": div_wall,
        "div_core": div_core,
        "div_discrete": float(np.linalg.norm(proj.div(u)) * dx / np.linalg.norm(u)),
        "ms_per_step": 1e3 * seconds / n_steps,
        "iters": stats.get("acc", {}).get("iterations", 0) / n_steps,
        "residual": stats.get("acc", {}).get("worst_residual", 0.0),
        "steps": n_steps,
    }


def projector_table(res):
    dx, n, _, omega, push, _ = setup(res)
    f = np.zeros((n, n, n, 3))
    f[..., 2] = push
    rng = np.random.default_rng(0)
    g = rng.standard_normal(f.shape)
    rows = []
    for label, kw in (("CG", {"precondition": False}), ("preconditioned CG", {})):
        proj = DomainProjector((n, n, n), (dx, dx, dx), omega, **kw)
        start = time.perf_counter()
        pf = proj(f)
        seconds = time.perf_counter() - start
        iters = proj.last_iters
        pg = proj(g)
        adjoint = abs(np.sum(g * pf) - np.sum(f * pg)) / abs(np.sum(g * pf))
        idem = np.linalg.norm(proj(pf) - pf) / np.linalg.norm(pf)
        div = np.linalg.norm(proj.div(pf)) / np.linalg.norm(proj.div(f))
        rows.append((label, iters, seconds, div, adjoint, idem))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=int, nargs="+", default=[12, 16, 24])
    parser.add_argument("--size-only", action="store_true", help="only the sphere-size table")
    cli = parser.parse_args()
    if not cli.size_only:
        main_tables(cli)

    # the same push and grid spacing in larger spheres, at 2.5 ms
    print(
        "\n| R (mm) | div at 2.5 ms, force | change of u, whole sphere | within 5 mm of the centre |"
    )
    print("|---|---|---|---|")
    for radius_mm in (10, 15, 20):
        kw = {"radius": radius_mm * 1e-3, "t_end": T_EARLY + 1e-4}
        res = round(1.6 * radius_mm)
        ref = run(res, "clamped", "force", **kw)
        acc = run(res, "clamped", "acc", **kw)
        diff = acc["u_early"] - ref["u_early"]
        near = ref["near_push"]
        whole = np.linalg.norm(diff) / np.linalg.norm(ref["u_early"])
        local = np.linalg.norm(diff[near]) / np.linalg.norm(ref["u_early"][near])
        row = f"| {radius_mm} | {ref['div_early']:.3f} | {100 * whole:.1f}% | {100 * local:.1f}% |"
        print(row, flush=True)


def main_tables(cli):

    print(
        "| R / dx | Solver | Iterations | Time (s) | div(P f) / div(f) | Self-adjoint error | P P f - P f |"
    )
    print("|---|---|---|---|---|---|---|")
    for res in cli.res:
        for label, iters, seconds, div, adjoint, idem in projector_table(res):
            row = f"| {res} | {label} | {iters} | {seconds:.2f} | {div:.1e} | {adjoint:.1e} | {idem:.1e} |"
            print(row, flush=True)

    cases = [
        ("clamped", "uniform", {}),
        ("slip", "uniform", {}),
        ("slip, no normal removal", "uniform", {"remove_normal": False}),
        ("clamped", "inclusion", {"inclusion": True}),
        ("slip, no normal removal", "inclusion", {"inclusion": True, "remove_normal": False}),
    ]
    print(
        "\n| Wall | Medium | R / dx | Scheme | div at 2.5 ms | change of u at 2.5 ms | div at 12 ms "
        "| within 2 cells of the wall | r < R/2 | discrete div | change of u at 12 ms "
        "| CG iterations per step | ms per step |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for wall, medium, kw in cases:
        bc = wall.split(",")[0]
        for res in cli.res if medium == "uniform" else cli.res[1:2]:
            ref = run(res, bc, "force", **kw)
            runs = [("force", ref), ("acc", run(res, bc, "acc", **kw))]
            if res == cli.res[1] and medium == "uniform":
                runs.append(("acc, tolerance 1e-5", run(res, bc, "acc", tol=1e-5, **kw)))
            for scheme, out in runs:
                change = ["", ""]
                if out is not ref:
                    for i, key in enumerate(("u_early", "u")):
                        rel = np.linalg.norm(out[key] - ref[key]) / np.linalg.norm(ref[key])
                        change[i] = f"{100 * rel:.1f}%"
                print(
                    f"| {wall} | {medium} | {res} | {scheme} | {out['div_early']:.3f} | {change[0]} "
                    f"| {out['div_all']:.3f} | {out['div_wall']:.3f} | {out['div_core']:.3f} "
                    f"| {out['div_discrete']:.1e} | {change[1]} | {out['iters']:.1f} "
                    f"| {out['ms_per_step']:.1f} |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
