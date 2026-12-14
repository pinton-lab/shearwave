"""Internal boundaries from a voxel mask: opts["domain"], clamped and free slip."""

import numpy as np
import pytest

from shearwave import compute_strain_tensor, domain_boundary, shear_fdtd
from shearwave.solver import _HAS_JAX, _face_coefficients, shear_fdtd_jax, stress_divergence

needs_jax = pytest.mark.skipif(not _HAS_JAX, reason="JAX not available")

N = 22
SHAPE = (N, N, N)
DX = 1e-3
RHO, MU = 1000.0, 2000.0
N_STEPS = 60


def _sphere(radius=7.5):
    grid = np.meshgrid(*(np.arange(N) - (N - 1) / 2,) * 3, indexing="ij")
    return sum(g**2 for g in grid) <= radius**2, grid


def _force():
    _, (x, y, z) = _sphere()
    blob = np.exp(-((x - 1) ** 2 + (y + 2) ** 2 + z**2) / 6.0).astype(np.float32)
    return 1e3 * blob, -4e2 * blob, 2e2 * blob


def _run(solver, n_steps=N_STEPS, **opts):
    dt = 0.3 * DX / (np.sqrt(MU / RHO) * np.sqrt(3.0))
    env = np.zeros(n_steps, np.float32)
    env[:10] = 1.0
    opts = {"env_t": env, "eta": 0.2, "vel_damp": 0.01, **opts}
    return solver(*_force(), RHO, MU, DX, DX, DX, dt, n_steps, opts=opts)[0]


def test_boundary_cells_and_normals():
    omega, grid = _sphere()
    boundary, normals = domain_boundary(omega)
    assert boundary.sum() > 0
    assert not (boundary & ~omega).any()
    length = np.linalg.norm(normals, axis=-1)
    np.testing.assert_allclose(length[boundary], 1.0, atol=1e-5)
    assert length[~boundary].max() == 0.0
    radial = np.stack(grid, axis=-1) / np.linalg.norm(np.stack(grid, axis=-1), axis=-1)[..., None]
    cosine = np.sum(normals * radial, axis=-1)[boundary]
    assert cosine.min() > 0.9  # outward, within about 25 degrees of the radius
    assert cosine.mean() > 0.98


def test_face_coefficients_at_the_surface():
    omega = np.zeros(SHAPE, bool)
    omega[5:15, 5:15, 5:15] = True
    field = np.full(SHAPE, 3.0)
    field[~omega] = 100.0  # values outside the domain must not matter
    clamped, _ = _face_coefficients(
        field, "harmonic", symmetric=False, domain={"omega": omega, "bc": "clamped"}
    )
    slip, _ = _face_coefficients(
        field, "harmonic", symmetric=False, domain={"omega": omega, "bc": "slip"}
    )
    assert clamped[0][4, 10, 10] == 3.0  # face between an outside and an inside cell
    assert clamped[0][14, 10, 10] == 3.0
    assert clamped[0][10, 10, 10] == 3.0
    assert clamped[0][2, 10, 10] == 0.0  # both cells outside
    assert slip[0][4, 10, 10] == 0.0
    assert slip[0][14, 10, 10] == 0.0
    assert slip[0][10, 10, 10] == 3.0


@pytest.mark.parametrize("bc", ["clamped", "slip"])
@pytest.mark.parametrize("symmetric", [False, True])
def test_operator_in_a_domain_is_self_adjoint_and_negative(bc, symmetric):
    omega, _ = _sphere()
    rng = np.random.default_rng(0)
    field = 1.0 + rng.random(SHAPE)
    faces, cells = _face_coefficients(field, "harmonic", symmetric, {"omega": omega, "bc": bc})
    u = rng.standard_normal((*SHAPE, 3)) * omega[..., None]
    w = rng.standard_normal((*SHAPE, 3)) * omega[..., None]
    c = (slice(1, -1),) * 3
    inside = omega[c][..., None]
    lu = stress_divergence(u, faces, (DX,) * 3, mu_cells=cells) * inside
    lw = stress_divergence(w, faces, (DX,) * 3, mu_cells=cells) * inside
    assert np.sum(w[c] * lu) == pytest.approx(np.sum(u[c] * lw), rel=1e-10)
    assert np.sum(u[c] * lu) < 0.0
    if bc == "slip" and not symmetric:
        # zero stress on the surface: a uniform displacement of the domain has no restoring force
        rigid = np.ones((*SHAPE, 3)) * omega[..., None]
        assert np.abs(stress_divergence(rigid, faces, (DX,) * 3) * inside).max() < 1e-6


def test_box_domain_clamped_equals_the_conservative_run():
    omega = np.ones(SHAPE, bool)
    ref = _run(shear_fdtd, mu_form="conservative")
    got = _run(shear_fdtd, domain=omega, force_projection="box")
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("bc", ["clamped", "slip"])
def test_displacement_stays_in_the_domain(bc):
    omega, _ = _sphere()
    u = _run(shear_fdtd, domain=omega, domain_bc=bc)
    assert np.abs(u).max() > 0
    assert np.abs(u[~omega]).max() == 0.0
    if bc == "slip":
        boundary, normals = domain_boundary(omega)
        normal_part = np.abs(np.sum(normals * u, axis=-1))[boundary]
        assert normal_part.max() < 1e-5 * np.abs(u).max()
        # the wall cells move along the surface
        assert np.abs(u[boundary]).max() > 1e-2 * np.abs(u).max()


def test_slip_and_clamped_differ_and_threads_agree():
    omega, _ = _sphere()
    clamped = _run(shear_fdtd, domain=omega)
    slip = _run(shear_fdtd, domain=omega, domain_bc="slip")
    assert np.abs(slip - clamped).max() > 0.05 * np.abs(clamped).max()
    for bc, ref in (("clamped", clamped), ("slip", slip)):
        other = _run(shear_fdtd, domain=omega, domain_bc=bc, n_threads=3, slab_bytes=30000)
        np.testing.assert_array_equal(ref, other)


@needs_jax
@pytest.mark.parametrize("bc", ["clamped", "slip"])
@pytest.mark.parametrize("mu_form", ["conservative", "symmetric"])
def test_jax_matches_numpy(bc, mu_form):
    omega, _ = _sphere()
    kw = {"domain": omega, "domain_bc": bc, "mu_form": mu_form}
    u_np = _run(shear_fdtd, **kw)
    u_jx = _run(shear_fdtd_jax, **kw)
    assert np.abs(u_jx - u_np).max() < 5e-5 * np.abs(u_np).max()


@needs_jax
def test_jax_gradient_with_a_slip_domain():
    import jax
    import jax.numpy as jnp

    omega, _ = _sphere()
    rng = np.random.default_rng(1)
    weight = jnp.asarray(rng.standard_normal((*SHAPE, 3)).astype(np.float32))
    dt = 0.25 * DX / (np.sqrt(1.3 * MU / RHO) * np.sqrt(3.0))
    env = np.zeros(40, np.float32)
    env[:10] = 1.0
    fx, fy, fz = _force()

    def loss(mu, bx):
        opts = {"env_t": env, "eta": 0.2, "domain": omega, "domain_bc": "slip"}
        opts["projection"] = "jax"
        u, _ = shear_fdtd_jax(bx, fy, fz, RHO, mu, DX, DX, DX, dt, 40, opts=opts)
        return jnp.sum(weight * u) * 1e9

    mu0 = jnp.asarray(MU * (1.0 + 0.2 * rng.random(SHAPE)).astype(np.float32))
    bx0 = jnp.asarray(fx)
    d_mu = jnp.asarray(rng.standard_normal(SHAPE).astype(np.float32)) * 30.0
    d_b = jnp.asarray(rng.standard_normal(SHAPE).astype(np.float32)) * 30.0
    g_mu, g_b = jax.grad(loss, argnums=(0, 1))(mu0, bx0)
    # central difference: the domain projection has no forward-mode derivative
    eps = 1e-2
    hi = loss(mu0 + eps * d_mu, bx0 + eps * d_b)
    lo = loss(mu0 - eps * d_mu, bx0 - eps * d_b)
    vjp = float(jnp.vdot(g_mu, d_mu) + jnp.vdot(g_b, d_b))
    assert vjp == pytest.approx(float(hi - lo) / (2 * eps), rel=2e-2)


def test_strain_in_a_domain_is_one_sided_at_the_wall():
    omega = np.zeros(SHAPE, bool)
    omega[5:15, 5:15, 5:15] = True
    x = np.arange(N, dtype=float)[:, None, None] * DX * np.ones(SHAPE)
    ux = np.where(omega, 2.0 * x, 0.0)  # du_x/dx = 2 inside, a jump at the wall
    zero = np.zeros(SHAPE)
    eps = compute_strain_tensor(ux, zero, zero, DX, DX, DX, domain=omega)
    np.testing.assert_allclose(eps[5:15, 5:15, 5:15, 0], 2.0, rtol=1e-12)
    assert np.abs(eps[~omega]).max() == 0.0
    plain = compute_strain_tensor(ux, zero, zero, DX, DX, DX)
    assert abs(plain[5, 10, 10, 0] - 2.0) > 1.0  # the central difference sees the jump


def test_option_errors():
    omega, _ = _sphere()
    with pytest.raises(ValueError, match="domain_bc"):
        _run(shear_fdtd, domain=omega, domain_bc="free")
    with pytest.raises(ValueError, match="shape"):
        _run(shear_fdtd, domain=omega[:-1])
    with pytest.raises(ValueError, match="mu_form"):
        _run(shear_fdtd, domain=omega, mu_form="local")
