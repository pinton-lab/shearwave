# ruff: noqa: E501
"""Fluid regions as cells of zero shear modulus, with the projection of the acceleration.

Part 1, shear decoupling. A solid sphere of radius R is surrounded by a fluid
shell (mu = 0) of a few cells inside a clamped wall. An inviscid fluid applies no
shear traction, so the torsional modes of the sphere must have the
traction-free frequencies of validate_sphere_modes.py,

    (l - 1) j_l(k R) - k R j_{l+1}(k R) = 0.

Part 2, transmission of the normal stress. A plane fluid layer divides a
clamped box. A push normal to the layer acts on one side. The displacement on
the other side is compared with that of the box without the layer. With
incompressible = "acc" the pressure transmits the push. With "force" nothing
crosses the layer.

Part 3, odd-even modes. For the runs of part 2 the content of the displacement
at the grid Nyquist wavenumber is measured in the fluid and in the solid,

    C = |second difference of u| / (4 |u|),  summed over the three axes,

which is 1 for a pure odd-even mode and (k dx)^2 / 4 for a smooth field.

Usage: python validation/validate_fluid_layer.py [--res 12 16] [--part 1 2]
"""

import argparse

import numpy as np
from validate_sphere_modes import sph_bessel, wall_root

from shearwave import DomainProjector, shear_fdtd

RADIUS = 10e-3
RHO, MU = 1000.0, 4000.0
CS = np.sqrt(MU / RHO)
N_PERIODS = 8


def sphere_mode(order, res, shell, mu_form, *, eta_fluid=0.0, tol=1e-6):
    dx = RADIUS / res
    n = 2 * (res + shell) + 5
    axis = (np.arange(n) - (n - 1) / 2) * dx
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2)
    solid = r <= RADIUS
    domain = r <= RADIUS + shell * dx
    mu = np.where(solid, MU, 0.0).astype(np.float32)
    k = wall_root(order, "slip") / RADIUS
    safe = np.where(r > 0, r, 1.0)
    radial = sph_bessel(order, k * safe) / safe**order * (z if order == 2 else 1.0)
    radial = np.where(solid & (r > 0), radial, 0.0)
    u0 = np.stack((-y * radial, x * radial, np.zeros_like(x)), axis=-1).astype(np.float32)
    # The analytic mode cut at the staircase surface is not discretely divergence-free. Its
    # divergent part would stay as a constant load on the fluid, which has no stiffness.
    projector = DomainProjector((n, n, n), (dx, dx, dx), domain, tol=1e-10)
    u0 = projector(u0).astype(np.float32)
    u0 *= 1e-6 / np.abs(u0).max()

    period = 2 * np.pi / (CS * k)
    dt = 0.4 * dx / (CS * np.sqrt(3.0))
    n_steps = int(np.ceil(N_PERIODS * period / dt))
    stats = {}
    opts = {"env_t": np.zeros(n_steps, np.float32), "initial_u": u0, "domain": domain}
    opts.update(mu_form=mu_form, incompressible="acc", projection_tol=tol, projection_stats=stats)
    if eta_fluid:
        opts["eta"] = np.where(solid, 0.0, eta_fluid).astype(np.float32)
    amp = np.zeros(n_steps)
    peak = np.zeros(n_steps)
    norm0 = float(np.sum(u0.astype(np.float64) ** 2))
    fluid = domain & ~solid

    last = {}

    def record(it, u):
        last["u"] = u
        amp[it] = np.sum(u * u0, dtype=np.float64) / norm0
        peak[it] = np.abs(u[fluid]).max()

    zero = np.zeros((n, n, n), np.float32)
    shear_fdtd(zero, None, None, RHO, mu, dx, dx, dx, dt, n_steps, opts, record)
    t = (np.arange(n_steps) + 1) * dt
    trial = CS * k * np.linspace(0.6, 1.6, 20001)
    spectrum = np.abs((np.hanning(n_steps) * amp) @ np.exp(-1j * np.outer(t, trial)))
    k_meas = trial[np.argmax(spectrum)] / CS * RADIUS
    return {
        "kR": k_meas,
        "exact": k * RADIUS,
        "flux": wall_root(order, "zero-flux", 1 if order == 1 else 0),
        "fluid_peak": peak.max() / 1e-6,
        "fluid_end": peak[-(n_steps // 8) :].max() / 1e-6,
        "nyquist": (nyquist_content(last["u"], fluid), nyquist_content(last["u"], solid)),
        "div": float(np.linalg.norm(projector.div(last["u"])) * dx / np.linalg.norm(last["u"])),
        "finite": bool(np.isfinite(amp).all()),
        "iters": stats["acc"]["iterations"] / n_steps,
    }


def nyquist_content(u, mask):
    num = den = 0.0
    for axis in range(3):
        second = np.roll(u, 1, axis) - 2 * u + np.roll(u, -1, axis)
        both = mask & np.roll(mask, 1, axis) & np.roll(mask, -1, axis)
        num += float(np.sum(second[both] ** 2))
        den += float(np.sum(u[both] ** 2))
    return np.sqrt(num / den) / 4 if den > 0 else 0.0


def layer_push(thickness, mode, *, eta_fluid=0.0, dx=0.5e-3, t_end=12e-3):
    nx = ny = 49
    nz = 65
    z_layer = 36
    x, y, z = np.meshgrid(*(np.arange(m) * dx for m in (nx, ny, nz)), indexing="ij")
    fluid = np.zeros((nx, ny, nz), bool)
    fluid[:, :, z_layer : z_layer + thickness] = True
    mu = np.where(fluid, 0.0, MU).astype(np.float32)
    centre = (nx // 2 * dx, ny // 2 * dx, (z_layer - 12) * dx)
    r2 = (x - centre[0]) ** 2 + (y - centre[1]) ** 2
    push = 1e3 * np.exp(-r2 / (2 * 2e-3**2) - (z - centre[2]) ** 2 / (2 * 2e-3**2))
    dt = 0.4 * dx / (CS * np.sqrt(3.0))
    n_steps = int(np.ceil(t_end / dt))
    env = (np.arange(n_steps) * dt < 1e-3).astype(np.float32)
    eta = np.where(fluid, eta_fluid, 0.2).astype(np.float32)
    opts = {"env_t": env, "eta": eta, "mu_form": "conservative", "incompressible": mode}
    opts.update(projection_tol=1e-6)
    probe = (nx // 2, ny // 2, z_layer + thickness + 8)
    below = (nx // 2, ny // 2, z_layer - 4)
    trace = np.zeros((n_steps, 2))
    content = []
    solid_far = ~fluid & (z > (z_layer + thickness) * dx)
    solid_far[[0, -1]] = solid_far[:, [0, -1]] = solid_far[:, :, [0, -1]] = False

    def record(it, u):
        trace[it] = u[probe][2], u[below][2]
        if (it + 1) % (n_steps // 4) == 0:
            content.append(
                (
                    nyquist_content(u, fluid),
                    nyquist_content(u, ~fluid),
                    np.abs(u[fluid]).max() if thickness else 0.0,
                    np.abs(u).max(),
                )
            )

    u = shear_fdtd(
        None, None, push.astype(np.float32), RHO, mu, dx, dx, dx, dt, n_steps, opts, record
    )[0]
    return {
        "trace": trace,
        "content": content,
        "far": float(np.linalg.norm(u[solid_far])),
        "finite": bool(np.isfinite(u).all()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=int, nargs="+", default=[12, 16])
    parser.add_argument("--part", type=int, nargs="+", default=[1, 2])
    cli = parser.parse_args()
    if 1 in cli.part:
        print(
            "| l | Form | Shell (cells) | R / dx | k R measured | traction-free | error | zero-flux | error | peak fluid displacement / initial peak | same, last period | C fluid | C solid | discrete div | CG iterations per step |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for order in (1, 2):
            for mu_form in ("conservative", "symmetric"):
                for shell in (1, 2, 3):
                    for res in cli.res if shell == 2 else cli.res[:1]:
                        out = sphere_mode(order, res, shell, mu_form)
                        print(
                            f"| {order} | {mu_form} | {shell} | {res} | {out['kR']:.4f} | {out['exact']:.4f} "
                            f"| {100 * (out['kR'] / out['exact'] - 1):+.2f}% | {out['flux']:.4f} "
                            f"| {100 * (out['kR'] / out['flux'] - 1):+.2f}% | {out['fluid_peak']:.2f} | {out['fluid_end']:.2f} "
                            f"| {out['nyquist'][0]:.3f} | {out['nyquist'][1]:.3f} | {out['div']:.1e} | {out['iters']:.1f} |",
                            flush=True,
                        )
        print(
            "\n| eta in the fluid (Pa s) | k R measured (l = 1, symmetric, shell 2, first resolution) | error | peak fluid displacement / initial peak | C fluid |"
        )
        print("|---|---|---|---|---|")
        for eta_fluid in (0.0, 0.02, 0.2):
            out = sphere_mode(1, cli.res[0], 2, "symmetric", eta_fluid=eta_fluid)
            print(
                f"| {eta_fluid} | {out['kR']:.4f} | {100 * (out['kR'] / out['exact'] - 1):+.2f}% | {out['fluid_peak']:.2f} | {out['nyquist'][0]:.3f} |",
                flush=True,
            )
    if 2 in cli.part:
        ref = layer_push(0, "acc")
        peak_ref = np.abs(ref["trace"][:, 0]).max()
        print(
            "\n| Layer (cells) | Scheme | eta in the fluid (Pa s) | peak u_z beyond the layer / no layer | waveform difference beyond the layer | C in the fluid at 3, 6, 9, 12 ms | C in the solid at 12 ms | peak fluid / peak overall at 12 ms |"
        )
        print("|---|---|---|---|---|---|---|---|")
        cases = [(t, "acc", e) for t in (1, 2, 3, 4) for e in (0.0, 0.02)] + [
            (3, "acc", 0.2),
            (3, "force", 0.0),
        ]
        for thickness, mode, eta_fluid in cases:
            out = layer_push(thickness, mode, eta_fluid=eta_fluid)
            a, b = out["trace"][:, 0], ref["trace"][:, 0]
            diff = np.linalg.norm(a - b) / np.linalg.norm(b)
            fluid_c = ", ".join(f"{c[0]:.3f}" for c in out["content"])
            last = out["content"][-1]
            print(
                f"| {thickness} | {mode} | {eta_fluid} | {np.abs(a).max() / peak_ref:.3f} | {100 * diff:.1f}% "
                f"| {fluid_c} | {last[1]:.3f} | {last[2] / last[3]:.2f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
