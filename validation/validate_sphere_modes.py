"""Torsional modes of an elastic sphere defined by a voxel mask.

The torsional (toroidal) modes of a homogeneous sphere of radius R are
divergence-free and have no radial displacement,

    l = 1:  u = j_1(k r) / r   * (-y, x, 0)
    l = 2:  u = j_2(k r) / r^2 * z (-y, x, 0)

with angular frequency omega = c_s k. The wavenumber follows from the wall:

    clamped wall:        j_l(k R) = 0
    traction-free wall:  (l - 1) j_l(k R) - k R j_{l+1}(k R) = 0

A torsional mode has no normal displacement, so free slip and a traction-free
wall are the same condition for it.

The free-slip wall of the solver sets the flux of each Cartesian component of
the displacement to zero on the faces of the wall, d u_i / d n = 0. On a curved
wall this is not the traction-free condition, which for a torsional mode reads
d u_phi / d r = u_phi / r. The zero-flux condition gives instead

    zero-flux wall:      d j_l(k r) / d r = 0 at r = R

The table reports the measured frequency against both.

The run starts from the analytic mode inside the mask with zero velocity, no
viscosity and no damping. The frequency is measured from the projection of the
displacement on the initial mode.

Usage: python validation/validate_sphere_modes.py [--res 8 12 16 24] [--jax]
"""

import argparse

import numpy as np

from shearwave import compute_strain_tensor, shear_fdtd
from shearwave.solver import shear_fdtd_jax

RADIUS = 10e-3
RHO, MU = 1000.0, 4000.0
CS = np.sqrt(MU / RHO)
N_PERIODS = 8


def sph_bessel(order, x):
    x = np.asarray(x, dtype=np.float64)
    j0 = np.sin(x) / x
    j1 = np.sin(x) / x**2 - np.cos(x) / x
    values = [j0, j1]
    for n in range(1, order):
        values.append((2 * n + 1) / x * values[n] - values[n - 1])
    return values[order]


def first_root(fn, lo=0.5, hi=12.0):
    xs = np.linspace(lo, hi, 4000)
    vals = fn(xs)
    i = np.flatnonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    a, b = xs[i], xs[i + 1]
    for _ in range(80):
        mid = 0.5 * (a + b)
        a, b = (mid, b) if np.sign(fn(mid)) == np.sign(fn(a)) else (a, mid)
    return 0.5 * (a + b)


def wall_root(order, bc, branch=0):
    """Root number ``branch`` of the wall condition ("clamped", "slip" or "zero-flux")."""
    if bc == "clamped":
        fn = lambda x: sph_bessel(order, x)  # noqa: E731
    elif bc == "slip":
        fn = lambda x: (order - 1) * sph_bessel(order, x) - x * sph_bessel(order + 1, x)  # noqa: E731
    else:
        fn = lambda x: sph_bessel(order - 1, x) - (order + 1) / x * sph_bessel(order, x)  # noqa: E731
    lo = 0.5
    for _ in range(branch + 1):
        root = first_root(fn, lo)
        lo = root + 0.05
    return root


def run(order, bc, res, *, use_jax=False, mu_form="conservative", branch=0):
    dx = RADIUS / res
    n = 2 * res + 5
    axis = (np.arange(n) - (n - 1) / 2) * dx
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2)
    omega = r <= RADIUS
    k = wall_root(order, bc, branch) / RADIUS
    safe = np.where(r > 0, r, 1.0)
    radial = sph_bessel(order, k * safe) / safe**order * (z if order == 2 else 1.0)
    radial = np.where(omega & (r > 0), radial, 0.0)
    u0 = np.stack((-y * radial, x * radial, np.zeros_like(x)), axis=-1).astype(np.float32)
    u0 *= 1e-6 / np.abs(u0).max()

    period = 2 * np.pi / (CS * k)
    dt = 0.4 * dx / (CS * np.sqrt(3.0))
    n_steps = int(np.ceil(N_PERIODS * period / dt))
    opts = {"env_t": np.zeros(n_steps, np.float32), "initial_u": u0, "domain": omega}
    opts.update(domain_bc=bc, mu_form=mu_form)
    zero = np.zeros((n, n, n), np.float32)
    norm0 = float(np.sum(u0.astype(np.float64) ** 2))
    if use_jax:
        args = (zero, None, None, RHO, MU, dx, dx, dx, dt, n_steps, opts)
        _, _, hist = shear_fdtd_jax(*args, snapshot_stride=1)
        amp = np.einsum("tijkc,ijkc->t", hist.astype(np.float64), u0) / norm0
        u_end = hist[-1]
    else:
        amp = np.zeros(n_steps)
        last = {}

        def record(it, u):
            amp[it] = np.sum(u * u0, dtype=np.float64) / norm0
            last["u"] = u

        shear_fdtd(zero, None, None, RHO, MU, dx, dx, dx, dt, n_steps, opts, record)
        u_end = last["u"]

    # frequency: peak of the windowed spectrum of amp(t), which starts at 1 with zero slope
    t = (np.arange(n_steps) + 1) * dt
    window = np.hanning(n_steps)
    trial = CS * k * np.linspace(0.6, 1.6, 20001)
    spectrum = np.abs((window * amp) @ np.exp(-1j * np.outer(t, trial)))
    omega_meas = trial[np.argmax(spectrum)]

    # divergence of the final displacement relative to its strain
    strain_domain = omega if bc == "slip" else None
    eps = compute_strain_tensor(
        *np.moveaxis(u_end.astype(np.float64), -1, 0), dx, dx, dx, strain_domain
    )
    trace = eps[..., :3].sum(axis=-1)
    full = np.sqrt((eps[..., :3] ** 2).sum(-1) + 0.5 * (eps[..., 3:] ** 2).sum(-1))

    def ratio(sel):
        return float(np.sqrt((trace[sel] ** 2).sum() / (full[sel] ** 2).sum()))

    return {
        "error": omega_meas / (CS * k) - 1.0,
        "kR": k * RADIUS,
        "kR_meas": omega_meas / CS * RADIUS,
        "div_all": ratio(omega),
        "div_wall": ratio(omega & (r > RADIUS - 2 * dx)),
        "div_core": ratio(r < 0.5 * RADIUS),
        "n": n,
        "steps": n_steps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=int, nargs="+", default=[8, 12, 16, 24])
    parser.add_argument("--jax", action="store_true", help="also run JAX at the first resolution")
    cli = parser.parse_args()
    # (wall, l, branch of the traction-free root, branch of the zero-flux root next to it)
    cases = [("clamped", 1, 0, None), ("clamped", 2, 0, None), ("slip", 1, 0, 1), ("slip", 2, 0, 0)]
    print(
        "| Wall | Form | l | R / dx | k R measured | exact | error | zero-flux value | error "
        "| div, whole sphere | within 2 cells of the wall | r < R/2 |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for bc, order, branch, flux_branch in cases:
        forms = ("conservative",) if bc == "clamped" else ("conservative", "symmetric")
        for mu_form in forms:
            for res in cli.res:
                out = run(order, bc, res, mu_form=mu_form, branch=branch)
                flux_txt = "| | "
                if flux_branch is not None:
                    flux = wall_root(order, "zero-flux", flux_branch)
                    flux_txt = f"| {flux:.4f} | {100 * (out['kR_meas'] / flux - 1):+.2f}% "
                print(
                    f"| {bc} | {mu_form} | {order} | {res} | {out['kR_meas']:.4f} "
                    f"| {out['kR']:.4f} | {100 * out['error']:+.2f}% {flux_txt}"
                    f"| {out['div_all']:.3f} | {out['div_wall']:.3f} | {out['div_core']:.3f} |",
                    flush=True,
                )
    if cli.jax:
        print("\n| Wall | l | R / dx | frequency error, NumPy | JAX |")
        print("|---|---|---|---|---|")
        for bc in ("clamped", "slip"):
            a = run(1, bc, cli.res[0])
            b = run(1, bc, cli.res[0], use_jax=True)
            print(
                f"| {bc} | 1 | {cli.res[0]} | {100 * a['error']:+.2f}% | {100 * b['error']:+.2f}% |"
            )


if __name__ == "__main__":
    main()
