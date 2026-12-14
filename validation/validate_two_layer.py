"""Reflection and transmission of a shear pulse at a plane interface between two media.

The box walls are clamped, so a plane wave cannot be used. The displacement is
u_y = phi(x, t) sin(pi y / Ly) sin(pi z / Lz), which is zero on the lateral walls
and is an eigenfunction of the lateral part of the discrete operator. For a
modulus that depends on x only, the solver then reduces exactly to

    rho phi_tt = (mu phi_x)_x - mu kappa^2 phi,

with kappa^2 the lateral eigenvalue. A wave of frequency omega has the
wavenumber k_i = sqrt(omega^2 rho_i / mu_i - kappa^2) in medium i, and continuity
of phi and of the shear stress mu phi_x at the interface gives

    R = (mu1 k1 - mu2 k2) / (mu1 k1 + mu2 k2),    T = 2 mu1 k1 / (mu1 k1 + mu2 k2).

For kappa = 0 these are (Z1 - Z2)/(Z1 + Z2) and 2 Z1/(Z1 + Z2) with Z = sqrt(rho mu).
The form mu * laplace(u) instead imposes continuity of phi_x, which gives
(k1 - k2)/(k1 + k2) and 2 k1/(k1 + k2).

The symmetric form is not tested here, because this displacement is not
divergence-free.

Usage: python validation/validate_two_layer.py [--ppw 10 20 30] [--threads 8]
"""

import argparse

import numpy as np

from shearwave import shear_fdtd

WAVELENGTH = 10e-3  # in medium 1 at the centre frequency, for kappa = 0
RHO1, MU1 = 1000.0, 1000.0
SIGMA = 0.8 * WAVELENGTH
LEFT = SOURCE_TO_INTERFACE = 8 * WAVELENGTH
RIGHT = 10 * WAVELENGTH
WIDTH = 3 * WAVELENGTH
FORMS = [
    ("local (existing)", {}),
    ("conservative, harmonic", {"mu_form": "conservative"}),
    ("conservative, arithmetic", {"mu_form": "conservative", "face_average": "arithmetic"}),
]


def run(ppw, mu2, rho2, opts, n_threads):
    dx = WAVELENGTH / ppw
    n_lat = int(round(WIDTH / dx)) + 1
    n_src, n_int = int(round(LEFT / dx)), int(round((LEFT + SOURCE_TO_INTERFACE) / dx))
    nx = n_int + int(round(RIGHT / dx)) + 1
    x = np.arange(nx) * dx
    x_interface = (n_int - 0.5) * dx  # the face between the last cell of medium 1 and medium 2
    mu = np.where(np.arange(nx) < n_int, MU1, mu2).astype(np.float32)
    rho = np.where(np.arange(nx) < n_int, RHO1, rho2).astype(np.float32)
    mu3, rho3 = (np.broadcast_to(a[:, None, None], (nx, n_lat, n_lat)).copy() for a in (mu, rho))

    k0 = 2 * np.pi / WAVELENGTH
    kappa2 = 2 * (4 / dx**2) * np.sin(np.pi / (2 * (n_lat - 1))) ** 2
    c1, c2 = np.sqrt(MU1 / RHO1), np.sqrt(mu2 / rho2)
    omega = c1 * np.sqrt(k0**2 + kappa2)
    k1, k2 = k0, np.sqrt(omega**2 / c2**2 - kappa2)
    vg1, vg2 = c1**2 * k1 / omega, c2**2 * k2 / omega

    lateral = np.sin(np.pi * np.arange(n_lat) / (n_lat - 1))
    pulse = np.exp(-((x - x[n_src]) ** 2) / (2 * SIGMA**2)) * np.cos(k0 * (x - x[n_src]))
    u0 = np.zeros((nx, n_lat, n_lat, 3), np.float32)
    u0[..., 1] = pulse[:, None, None] * lateral[None, :, None] * lateral[None, None, :]

    # probes: half way to the interface, and 3 wavelengths behind it
    p1, p2 = (n_src + n_int) // 2, n_int + int(round(3 * WAVELENGTH / dx))
    d1 = x_interface - x[p1]
    t_split = (x[p1] - x[n_src] + d1) / vg1
    t_end1 = (x[p1] - x[n_src] + 2 * d1 + 3.5 * SIGMA) / vg1
    t_end = max(t_end1, SOURCE_TO_INTERFACE / vg1 + (x[p2] - x_interface) / vg2 + 5 * SIGMA / vg1)
    dt = 0.5 * dx / (max(c1, c2) * np.sqrt(3.0))
    n_steps = int(np.ceil(t_end / dt))
    mid = n_lat // 2
    trace = np.zeros((n_steps, 2))

    def record(it, u):
        trace[it] = u[p1, mid, mid, 1], u[p2, mid, mid, 1]

    zero = np.zeros((nx, n_lat, n_lat), np.float32)
    run_opts = {"env_t": np.zeros(n_steps, np.float32), "initial_u": u0, "n_threads": n_threads}
    shear_fdtd(None, zero, None, rho3, mu3, dx, dx, dx, dt, n_steps, {**run_opts, **opts}, record)

    t = (np.arange(n_steps) + 1) * dt
    kernel = np.exp(-1j * omega * t) * dt
    incident = np.sum(trace[:, 0] * kernel * (t < t_split))
    reflected = np.sum(trace[:, 0] * kernel * ((t >= t_split) & (t < t_end1)))
    transmitted = np.sum(trace[:, 1] * kernel)
    r_complex = (
        reflected / incident * np.exp(2j * k1 * d1)
    )  # remove the round trip to the interface
    r_meas = np.sign(r_complex.real) * abs(reflected / incident)
    t_meas = abs(transmitted / incident)
    exact = ((MU1 * k1 - mu2 * k2) / (MU1 * k1 + mu2 * k2), 2 * MU1 * k1 / (MU1 * k1 + mu2 * k2))
    local = ((k1 - k2) / (k1 + k2), 2 * k1 / (k1 + k2))
    return r_meas, t_meas, exact, local, (nx, n_lat, n_lat), n_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppw", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--threads", type=int, default=8)
    cli = parser.parse_args()
    cases = [
        ("mu2 = 4 mu1, rho2 = rho1", 4 * MU1, RHO1),
        ("mu2 = 4 mu1, rho2 = 2 rho1", 4 * MU1, 2 * RHO1),
    ]
    for label, mu2, rho2 in cases:
        print(f"\n## {label}\n")
        first = True
        for ppw in cli.ppw:
            for name, opts in FORMS:
                r, t, exact, local, shape, n_steps = run(ppw, mu2, rho2, opts, cli.threads)
                if first:
                    print(f"Stress-continuous interface: R = {exact[0]:+.4f}, T = {exact[1]:.4f}.")
                    print(
                        f"Gradient-continuous interface: R = {local[0]:+.4f}, T = {local[1]:.4f}.\n"
                    )
                    print("| Points per wavelength | Form | R | T | error of R | error of T |")
                    print("|---|---|---|---|---|---|")
                    first = False
                print(
                    f"| {ppw} | {name} | {r:+.4f} | {t:.4f} "
                    f"| {r - exact[0]:+.4f} | {t - exact[1]:+.4f} |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
