"""Projection on a masked domain and opts["incompressible"] = "acc"."""

import numpy as np
import pytest

from shearwave import shear_fdtd
from shearwave.solver import (
    _HAS_JAX,
    DomainProjector,
    _domain_projector_jax,
    project_vector_field,
    shear_fdtd_jax,
)

needs_jax = pytest.mark.skipif(not _HAS_JAX, reason="JAX not available")

N = 20
SHAPE = (N, N, N)
DX = 1e-3
SPACING = (DX, DX, DX)
RHO, MU = 1000.0, 2000.0


def _sphere(radius=6.5):
    grid = np.meshgrid(*(np.arange(N) - (N - 1) / 2,) * 3, indexing="ij")
    return sum(g**2 for g in grid) <= radius**2, grid


def _force():
    _, (x, y, z) = _sphere()
    blob = np.exp(-((x - 1) ** 2 + (y + 2) ** 2 + z**2) / 6.0).astype(np.float32)
    return 1e3 * blob, -4e2 * blob, 2e2 * blob


def _run(solver, n_steps=40, **opts):
    dt = 0.3 * DX / (np.sqrt(MU / RHO) * np.sqrt(3.0))
    env = np.zeros(n_steps, np.float32)
    env[:10] = 1.0
    opts = {"env_t": env, "eta": 0.2, "vel_damp": 0.01, **opts}
    return solver(*_force(), RHO, MU, DX, DX, DX, dt, n_steps, opts=opts)[0]


def _div_ratio(proj, u):
    """Norm of D u over the norm of the gradient scale of u."""
    return np.linalg.norm(proj.div(u)) * DX / np.linalg.norm(u)


@pytest.mark.parametrize("precondition", [False, True])
def test_projector_is_an_orthogonal_projection(precondition):
    omega, _ = _sphere()
    proj = DomainProjector(SHAPE, SPACING, omega, tol=1e-12, precondition=precondition)
    rng = np.random.default_rng(0)
    f = rng.standard_normal((*SHAPE, 3))
    g = rng.standard_normal((*SHAPE, 3))
    pf, pg = proj(f), proj(g)
    assert np.abs(pf[~omega]).max() == 0.0
    assert np.linalg.norm(proj.div(pf)) < 1e-9 * np.linalg.norm(proj.div(f))
    np.testing.assert_allclose(proj(pf), pf, atol=1e-9 * np.abs(pf).max())  # idempotent
    assert np.sum(g * pf) == pytest.approx(np.sum(f * pg), rel=1e-9)  # self-adjoint
    assert np.sum(pf * (f * omega[..., None] - pf)) == pytest.approx(0.0, abs=1e-8 * np.sum(f * f))


def test_projector_div_and_adjoint_are_adjoint():
    omega, _ = _sphere()
    proj = DomainProjector(SHAPE, SPACING, omega)
    rng = np.random.default_rng(1)
    f = rng.standard_normal((*SHAPE, 3))
    p = rng.standard_normal(SHAPE)
    assert np.sum(p * proj.div(f)) == pytest.approx(np.sum(f * proj.div_adjoint(p)), rel=1e-12)


def test_no_flux_through_the_surface():
    """D is evaluated on the dilated domain, so the flux out of Omega is removed too."""
    omega, _ = _sphere()
    proj = DomainProjector(SHAPE, SPACING, omega, tol=1e-11)
    pf = proj(np.stack(_force(), axis=-1))
    shell = (proj.support > 0) & ~omega
    assert shell.sum() > 0
    assert np.abs(proj.div(pf)[shell]).max() < 1e-8 * np.abs(proj.div(np.stack(_force(), -1))).max()


def test_without_a_mask_it_is_the_box_projection():
    f = _force()
    ref = np.stack(project_vector_field(*f, DX, DX, DX, 1e-9, 4000), axis=-1)
    got = DomainProjector(SHAPE, SPACING, tol=1e-10)(np.stack(f, axis=-1))
    assert np.abs(got - ref).max() < 2e-5 * np.abs(ref).max()


def test_preconditioner_and_warm_start_reduce_iterations():
    omega, _ = _sphere()
    f = np.stack(_force(), axis=-1)
    plain = DomainProjector(SHAPE, SPACING, omega, precondition=False)
    fast = DomainProjector(SHAPE, SPACING, omega, warm_start=True)
    a, b = plain(f), fast(f)
    np.testing.assert_allclose(a, b, atol=1e-6 * np.abs(a).max())
    assert fast.last_iters < plain.last_iters
    first = fast.last_iters
    fast(1.01 * f)
    assert fast.last_iters < first


def test_floor_stops_on_a_divergence_free_field():
    omega, _ = _sphere()
    proj = DomainProjector(SHAPE, SPACING, omega)
    pf = proj(np.stack(_force(), axis=-1))
    first = proj.last_iters
    again = proj(pf)
    assert proj.last_iters < first
    assert np.abs(again - pf).max() < 1e-7 * np.abs(pf).max()
    exact = DomainProjector(SHAPE, SPACING, omega, tol=1e-14)
    pf = exact(np.stack(_force(), axis=-1))
    again = exact(pf)  # a right-hand side of rounding errors
    assert exact.last_iters <= 3
    assert np.abs(again - pf).max() < 1e-10 * np.abs(pf).max()


def test_default_force_projection_with_a_domain():
    omega, _ = _sphere()
    default = _run(shear_fdtd, domain=omega)
    explicit = _run(shear_fdtd, domain=omega, force_projection="domain")
    box = _run(shear_fdtd, domain=omega, force_projection="box")
    np.testing.assert_array_equal(default, explicit)
    assert np.abs(default - box).max() > 1e-3 * np.abs(box).max()


@pytest.mark.parametrize("bc", ["clamped", "slip"])
def test_acc_keeps_the_displacement_divergence_free(bc):
    omega, _ = _sphere()
    kw = {"domain": omega, "domain_bc": bc, "slip_normal_removal": False}
    stats = {}
    u_force = _run(shear_fdtd, **kw).astype(np.float64)
    u_acc = _run(shear_fdtd, incompressible="acc", projection_stats=stats, **kw).astype(np.float64)
    proj = DomainProjector(SHAPE, SPACING, omega)
    assert _div_ratio(proj, u_acc) < 1e-4 * _div_ratio(proj, u_force)
    assert stats["acc"]["calls"] == 40
    assert stats["acc"]["worst_residual"] < 1e-6
    assert np.abs(u_acc[~omega]).max() == 0.0


def test_acc_without_a_domain_and_threads():
    u_force = _run(shear_fdtd).astype(np.float64)
    u_acc = _run(shear_fdtd, incompressible="acc")
    u_thr = _run(shear_fdtd, incompressible="acc", n_threads=3, slab_bytes=30000)
    np.testing.assert_array_equal(u_acc, u_thr)
    proj = DomainProjector(SHAPE, SPACING)
    assert _div_ratio(proj, u_acc.astype(np.float64)) < 1e-4 * _div_ratio(proj, u_force)


def test_default_run_is_unchanged_by_the_new_options():
    ref = _run(shear_fdtd)
    got = _run(shear_fdtd, incompressible="force", force_projection="box")
    np.testing.assert_array_equal(ref, got)


@needs_jax
def test_jax_projector_matches_numpy_and_is_self_adjoint():
    import jax
    import jax.numpy as jnp

    omega, _ = _sphere()
    ref = DomainProjector(SHAPE, SPACING, omega)
    proj = _domain_projector_jax(SHAPE, SPACING, omega, 1e-6, 4000, True)  # noqa: FBT003
    rng = np.random.default_rng(2)
    f = rng.standard_normal((*SHAPE, 3)).astype(np.float32)
    g = rng.standard_normal((*SHAPE, 3)).astype(np.float32)
    pf = np.asarray(proj(jnp.asarray(f)))
    assert np.abs(pf - ref(f)).max() < 1e-4 * np.abs(pf).max()
    grad = jax.grad(lambda x: jnp.sum(proj(x) * g))(jnp.asarray(f))
    assert np.abs(np.asarray(grad) - ref(g)).max() < 1e-4 * np.abs(g).max()


@needs_jax
@pytest.mark.parametrize("bc", ["clamped", "slip"])
@pytest.mark.parametrize("mode", ["force", "acc"])
def test_jax_matches_numpy(bc, mode):
    omega, _ = _sphere()
    kw = {"domain": omega, "domain_bc": bc, "incompressible": mode}
    u_np = _run(shear_fdtd, **kw)
    u_jx = _run(shear_fdtd_jax, **kw)
    assert np.abs(u_jx - u_np).max() < 2e-4 * np.abs(u_np).max()
    u_jj = _run(shear_fdtd_jax, projection="jax", **kw)
    assert np.abs(u_jj - u_np).max() < 2e-4 * np.abs(u_np).max()


@needs_jax
def test_jax_gradient_with_acc():
    import jax
    import jax.numpy as jnp

    omega, _ = _sphere()
    rng = np.random.default_rng(3)
    weight = jnp.asarray(rng.standard_normal((*SHAPE, 3)).astype(np.float32))
    dt = 0.25 * DX / (np.sqrt(1.3 * MU / RHO) * np.sqrt(3.0))
    env = np.zeros(20, np.float32)
    env[:10] = 1.0
    fx, fy, fz = _force()

    def loss(mu, bx):
        opts = {"env_t": env, "eta": 0.2, "domain": omega, "domain_bc": "slip"}
        opts.update(incompressible="acc", projection="jax", projection_tol_jax=1e-7)
        u, _ = shear_fdtd_jax(bx, fy, fz, RHO, mu, DX, DX, DX, dt, 20, opts=opts)
        return jnp.sum(weight * u) * 1e9

    mu0 = jnp.asarray(MU * (1.0 + 0.2 * rng.random(SHAPE)).astype(np.float32))
    bx0 = jnp.asarray(fx)
    d_mu = jnp.asarray(rng.standard_normal(SHAPE).astype(np.float32)) * 30.0
    d_b = jnp.asarray(rng.standard_normal(SHAPE).astype(np.float32)) * 30.0
    g_mu, g_b = jax.grad(loss, argnums=(0, 1))(mu0, bx0)
    eps = 1e-2
    fd = (loss(mu0 + eps * d_mu, bx0 + eps * d_b) - loss(mu0 - eps * d_mu, bx0 - eps * d_b)) / (
        2 * eps
    )
    vjp = float(jnp.vdot(g_mu, d_mu) + jnp.vdot(g_b, d_b))
    assert vjp == pytest.approx(float(fd), rel=5e-2)


def test_option_errors():
    omega, _ = _sphere()
    with pytest.raises(ValueError, match="incompressible"):
        _run(shear_fdtd, incompressible="pressure")
    with pytest.raises(ValueError, match="force_projection"):
        _run(shear_fdtd, force_projection="domain")
    with pytest.raises(ValueError, match="force_projection"):
        _run(shear_fdtd, domain=omega, incompressible="acc", force_projection="box")


def test_slip_normal_removal_adds_divergence_with_acc():
    omega, _ = _sphere()
    kw = {"domain": omega, "domain_bc": "slip", "incompressible": "acc"}
    proj = DomainProjector(SHAPE, SPACING, omega)
    with_fix = _div_ratio(proj, _run(shear_fdtd, **kw).astype(np.float64))
    without = _div_ratio(proj, _run(shear_fdtd, slip_normal_removal=False, **kw).astype(np.float64))
    assert without < 1e-3 * with_fix
