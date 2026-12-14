"""Stability check of the explicit Kelvin-Voigt update (opts["stability_check"])."""

import warnings

import numpy as np
import pytest

from shearwave import kelvin_voigt_stability, shear_fdtd
from shearwave.solver import _HAS_JAX, _laplacian_lambda_max, shear_fdtd_jax

SHAPE = (12, 11, 10)
SPACING = (1.0e-3, 1.1e-3, 0.9e-3)
RHO = 1000.0
MU = 4000.0
N_STEPS = 400

# (eta fraction of the limit taken by 2B, vel_damp)
CASES = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.05), (0.5, 0.05), (0.9, 0.02)]


def _setup(ratio, visc_share, vel_damp):
    """Time step and viscosity that put A + 2B at ``ratio`` times the limit."""
    lam = _laplacian_lambda_max(SHAPE, SPACING)
    limit = 2.0 + 2.0 / (1.0 - vel_damp)
    total = ratio * limit
    a, b = (1.0 - visc_share) * total, 0.5 * visc_share * total
    dt = np.sqrt(a * RHO / (MU * lam))
    eta = b * RHO / (dt * lam)
    return dt, eta


def _run(solver, ratio, visc_share, vel_damp, check):
    dt, eta = _setup(ratio, visc_share, vel_damp)
    rng = np.random.default_rng(0)
    u0 = rng.standard_normal((*SHAPE, 3)).astype(np.float32)
    opts = {"eta": eta, "vel_damp": vel_damp, "initial_u": u0, "stability_check": check}
    if solver is shear_fdtd_jax:
        opts["projection"] = "none"
        opts["env_t"] = np.zeros(N_STEPS, np.float32)
    force = np.zeros(SHAPE, np.float32)
    u, _ = solver(force, None, None, RHO, MU, *SPACING, dt, N_STEPS, opts=opts)
    return float(np.abs(u0).max()), np.asarray(u)


def test_limit_formula():
    lam = _laplacian_lambda_max(None, SPACING)
    assert lam == pytest.approx(4.0 * sum(1.0 / d**2 for d in SPACING))
    assert _laplacian_lambda_max(SHAPE, SPACING) < lam
    dt = 1e-4
    res = kelvin_voigt_stability(RHO, MU, 0.3, *SPACING, dt, vel_damp=0.05)
    assert res["A"] == pytest.approx(MU / RHO * dt**2 * lam)
    assert res["B"] == pytest.approx(0.3 / RHO * dt * lam)
    assert res["sum"] == pytest.approx(res["A"] + 2 * res["B"])
    assert res["limit"] == pytest.approx(2.0 + 2.0 / 0.95)
    # without viscosity or damping the limit is the usual CFL condition
    c = np.sqrt(MU / RHO)
    dt_cfl = 1.0 / (c * np.sqrt(sum(1.0 / d**2 for d in SPACING)))
    assert kelvin_voigt_stability(RHO, MU, None, *SPACING, 0.999 * dt_cfl)["stable"]
    assert not kelvin_voigt_stability(RHO, MU, None, *SPACING, 1.001 * dt_cfl)["stable"]


def test_fields_use_the_largest_value():
    mu = np.full(SHAPE, MU)
    mu[5, 5, 5] = 4 * MU
    uniform = kelvin_voigt_stability(RHO, 4 * MU, None, *SPACING, 1e-4, shape=SHAPE)
    assert kelvin_voigt_stability(RHO, mu, None, *SPACING, 1e-4)["A"] == pytest.approx(uniform["A"])


@pytest.mark.parametrize(("visc_share", "vel_damp"), CASES)
def test_numpy_limit_is_sharp(visc_share, vel_damp):
    """2% below the limit the run stays bounded, 2% above it grows."""
    u0, u = _run(shear_fdtd, 0.98, visc_share, vel_damp, "raise")
    assert np.isfinite(u).all()
    assert np.abs(u).max() < 10 * u0
    with np.errstate(all="ignore"):
        u0, u = _run(shear_fdtd, 1.02, visc_share, vel_damp, "off")
    assert not np.isfinite(u).all() or np.abs(u).max() > 1e3 * u0


@pytest.mark.parametrize("solver", ["numpy", "jax"])
def test_raise_warn_off(solver):
    if solver == "jax" and not _HAS_JAX:
        pytest.skip("JAX not available")
    fn = shear_fdtd if solver == "numpy" else shear_fdtd_jax
    with pytest.raises(ValueError, match="unstable"):
        _run(fn, 1.02, 0.5, 0.0, "raise")
    with pytest.warns(RuntimeWarning, match="unstable"), np.errstate(all="ignore"):
        _run(fn, 1.02, 0.5, 0.0, "warn")
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("error", RuntimeWarning)
        _run(fn, 1.02, 0.5, 0.0, "off")
        _run(fn, 0.98, 0.5, 0.0, "raise")
    with pytest.raises(ValueError, match="stability_check"):
        _run(fn, 0.5, 0.0, 0.0, "sometimes")


def test_damping_raises_the_limit():
    """A step above A = 4 is stable when vel_damp makes the limit larger."""
    vel_damp = 0.05
    limit = 2.0 + 2.0 / (1.0 - vel_damp)
    ratio = 4.05 / limit
    assert 4.0 < ratio * limit < limit
    u0, u = _run(shear_fdtd, ratio, 0.0, vel_damp, "raise")
    assert np.abs(u).max() < 10 * u0
    with pytest.raises(ValueError, match="unstable"):
        _run(shear_fdtd, ratio * limit / 4.0, 0.0, 0.0, "raise")


def test_check_does_not_change_a_stable_run():
    _, on = _run(shear_fdtd, 0.6, 0.3, 0.01, "raise")
    _, off = _run(shear_fdtd, 0.6, 0.3, 0.01, "off")
    np.testing.assert_array_equal(on, off)


def test_wall_voxels_are_ignored():
    """Values on the clamped wall voxels do not enter the update or the check."""
    dt, _ = _setup(0.9, 0.0, 0.0)
    mu = np.full(SHAPE, MU, np.float32)
    mu[0], mu[:, -1] = 100 * MU, 100 * MU
    force = np.zeros(SHAPE, np.float32)
    shear_fdtd(force, None, None, RHO, mu, *SPACING, dt, 5)


@pytest.mark.skipif(not _HAS_JAX, reason="JAX not available")
def test_jax_skips_the_check_under_tracing():
    import jax

    dt, _ = _setup(0.5, 0.0, 0.0)
    force = np.zeros(SHAPE, np.float32)
    force[6, 5, 5] = 1.0
    opts = {"env_t": np.ones(4, np.float32), "projection": "none"}

    def loss(mu):
        u, _ = shear_fdtd_jax(force, None, None, RHO, mu, *SPACING, dt, 4, opts=opts)
        return (u**2).sum()

    # 100 times the modulus is far above the limit, but mu is a tracer here
    assert np.isfinite(float(jax.grad(loss)(100.0 * MU)))
    with pytest.raises(ValueError, match="unstable"):
        loss(100.0 * MU)
