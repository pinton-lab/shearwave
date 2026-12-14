"""Numerical test of the stability limit of the explicit Kelvin-Voigt update.

For several combinations of viscosity and velocity damping the time step is
set so that A + 2B is a given fraction of the limit 2 + 2/(1 - vel_damp). The
solver is started from random displacements and the growth factor per step is
measured over the last steps. It is compared with the largest root of

    z^2 - [1 + k (1 - A - B)] z + k (1 - B) = 0,    k = 1 - vel_damp,

evaluated at the largest eigenvalue of the discrete Laplacian.

Usage: python validation/validate_stability.py
"""

import numpy as np

from shearwave import kelvin_voigt_stability, shear_fdtd

SHAPE = (24, 22, 20)
SPACING = (1.0e-3, 1.1e-3, 0.9e-3)
RHO, MU = 1000.0, 4000.0
N_STEPS, N_FIT = 600, 100
RATIOS = (0.90, 0.98, 1.00, 1.02, 1.10)
# (share of the limit taken by the viscous term 2B, vel_damp)
CASES = [(0.0, 0.0), (0.5, 0.0), (0.9, 0.0), (0.0, 0.05), (0.5, 0.05), (0.9, 0.02)]


def setup(ratio, visc_share, vel_damp):
    lam = kelvin_voigt_stability(RHO, MU, None, *SPACING, 1.0, shape=SHAPE)["lambda_max"]
    total = ratio * (2.0 + 2.0 / (1.0 - vel_damp))
    a, b = (1.0 - visc_share) * total, 0.5 * visc_share * total
    dt = np.sqrt(a * RHO / (MU * lam))
    return dt, b * RHO / (dt * lam), a, b


def predicted(a, b, vel_damp):
    k = 1.0 - vel_damp
    return float(np.abs(np.roots([1.0, -(1.0 + k * (1.0 - a - b)), k * (1.0 - b)])).max())


def measured(dt, eta, vel_damp):
    rng = np.random.default_rng(0)
    u0 = rng.standard_normal((*SHAPE, 3)).astype(np.float32)
    norms = []
    opts = {"eta": eta, "vel_damp": vel_damp, "initial_u": u0, "stability_check": "off"}
    force = np.zeros(SHAPE, np.float32)
    with np.errstate(all="ignore"):
        shear_fdtd(
            force, None, None, RHO, MU, *SPACING, dt, N_STEPS, opts=opts,
            callback=lambda _it, u: norms.append(float(np.sqrt((u.astype(np.float64) ** 2).sum()))),
        )  # fmt: skip
    norms = np.asarray(norms)
    good = norms[np.isfinite(norms) & (norms > 0)]
    # ratio of the largest norms in two consecutive windows, so that the
    # beating of the modes of a stable run does not count as growth
    late, early = good[-N_FIT:].max(), good[-2 * N_FIT : -N_FIT].max()
    return float((late / early) ** (1.0 / N_FIT))


def main():
    print(
        "| 2B share | vel_damp | limit | (A+2B)/limit | A | B | check "
        "| growth per step, predicted | measured |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    worst = 0.0
    for visc_share, vel_damp in CASES:
        for ratio in RATIOS:
            dt, eta, a, b = setup(ratio, visc_share, vel_damp)
            res = kelvin_voigt_stability(RHO, MU, eta, *SPACING, dt, vel_damp=vel_damp, shape=SHAPE)
            zp, zm = predicted(a, b, vel_damp), measured(dt, eta, vel_damp)
            if ratio != 1.0:
                assert res["stable"] == (ratio < 1.0)
                assert (zm > 1.0 + 1e-3) == (ratio > 1.0), (visc_share, vel_damp, ratio, zm)
            if ratio > 1.0:
                worst = max(worst, abs(zm - zp) / zp)
            print(
                f"| {visc_share:.1f} | {vel_damp:.2f} | {res['limit']:.3f} | {ratio:.2f} "
                f"| {a:.3f} | {b:.3f} "
                f"| {'stable' if res['stable'] else 'unstable'} | {zp:.4f} | {zm:.4f} |"
            )
    print(
        f"\nLargest difference of predicted and measured growth above the limit: {100 * worst:.2f}%"
    )


if __name__ == "__main__":
    main()
