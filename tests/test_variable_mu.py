"""Non-uniform shear modulus: opts["mu_form"] and the face-based stress divergence."""

import numpy as np
import pytest

from shearwave import cross_term_modulus, face_average_fields, shear_fdtd, stress_divergence
from shearwave.solver import _HAS_JAX, laplacian_center, project_vector_field, shear_fdtd_jax

needs_jax = pytest.mark.skipif(not _HAS_JAX, reason="JAX not available")

SHAPE = (18, 16, 14)
SPACING = (1.0e-3, 1.2e-3, 0.9e-3)
RHO = 1000.0
N_STEPS = 50


def _mu_field(rng, contrast=4.0):
    mu = np.full(SHAPE, 2000.0, np.float32)
    mu[SHAPE[0] // 2 :] *= contrast
    mu *= 1.0 + 0.2 * rng.random(SHAPE).astype(np.float32)
    return mu


def _wall_zero(rng):
    u = rng.standard_normal((*SHAPE, 3))
    u[0], u[-1], u[:, 0], u[:, -1], u[:, :, 0], u[:, :, -1] = 0, 0, 0, 0, 0, 0
    return u


def _force():
    x, y, z = np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij")
    blob = np.exp(-((x - 6) ** 2 + (y - 8) ** 2 + (z - 7) ** 2) / 5.0).astype(np.float32)
    return 1e3 * blob, -5e2 * blob, 2e2 * blob


def _run(solver, mu, eta=0.2, **opts):
    dt = 0.25 * min(SPACING) / (np.sqrt(np.max(mu) / RHO) * np.sqrt(3.0))
    env = np.zeros(N_STEPS, np.float32)
    env[:8] = 1.0
    opts = {"env_t": env, "eta": eta, "vel_damp": 0.01, **opts}
    return solver(*_force(), RHO, mu, *SPACING, dt, N_STEPS, opts=opts)[0]


def test_face_averages():
    field = np.ones(SHAPE)
    field[5] = 4.0
    field[9] = 0.0
    hx, hy, hz = face_average_fields(field, "harmonic")
    ax, _, _ = face_average_fields(field, "arithmetic")
    assert hx.shape == (SHAPE[0] - 1, SHAPE[1], SHAPE[2])
    assert hy.shape == (SHAPE[0], SHAPE[1] - 1, SHAPE[2])
    assert hz.shape == (SHAPE[0], SHAPE[1], SHAPE[2] - 1)
    assert hx[4, 0, 0] == pytest.approx(1.6)  # 2*1*4/(1+4)
    assert ax[4, 0, 0] == pytest.approx(2.5)
    assert hx[8, 0, 0] == 0.0  # no stress across the face of a fluid cell
    assert hx[9, 0, 0] == 0.0
    assert ax[8, 0, 0] == pytest.approx(0.5)
    assert hy[9].max() == 0.0  # both cells fluid
    assert np.isfinite(hx).all()


def test_uniform_modulus_gives_the_laplacian():
    rng = np.random.default_rng(0)
    u = _wall_zero(rng)
    faces = face_average_fields(np.full(SHAPE, 3.0))
    div = stress_divergence(u, faces, SPACING)
    for comp in range(3):
        lap = laplacian_center(u[..., comp], *SPACING)[1:-1, 1:-1, 1:-1]
        np.testing.assert_allclose(div[..., comp], 3.0 * lap, rtol=1e-10, atol=1e-3)


@pytest.mark.parametrize("average", ["harmonic", "arithmetic"])
@pytest.mark.parametrize("symmetric", [False, True])
def test_operator_is_self_adjoint_and_negative(symmetric, average):
    rng = np.random.default_rng(1)
    mu = _mu_field(rng, contrast=50.0).astype(np.float64)
    mu[4:7, 4:7, 4:7] = 0.0  # a fluid inclusion
    faces = face_average_fields(mu, average)
    cells = cross_term_modulus(mu, faces, average) if symmetric else None
    u, w = _wall_zero(rng), _wall_zero(rng)
    c = (slice(1, -1),) * 3
    lu = stress_divergence(u, faces, SPACING, mu_cells=cells)
    lw = stress_divergence(w, faces, SPACING, mu_cells=cells)
    assert np.sum(w[c] * lu) == pytest.approx(np.sum(u[c] * lw), rel=1e-10)
    assert np.sum(u[c] * lu) < 0.0
    assert np.sum(w[c] * lw) < 0.0
    # the highest (checkerboard) mode is the one most at risk of a positive energy
    idx = np.indices(SHAPE).sum(axis=0)
    checker = np.zeros((*SHAPE, 3))
    checker[c] = np.where(idx % 2 == 0, 1.0, -1.0)[c][..., None] * rng.standard_normal(3)
    assert np.sum(checker[c] * stress_divergence(checker, faces, SPACING, mu_cells=cells)) <= 0.0


def test_cross_term_modulus():
    mu = np.ones(SHAPE)
    mu[9] = 0.0
    faces = face_average_fields(mu, "harmonic")
    cells = cross_term_modulus(mu, faces, "harmonic")
    assert cells[9].max() == 0.0
    assert cells[8].max() == 0.0  # solid cells next to the fluid
    assert cells[10].max() == 0.0
    assert cells[7].min() == 1.0
    assert cross_term_modulus(mu, face_average_fields(mu, "arithmetic"), "arithmetic") is mu


def test_symmetric_part_vanishes_for_a_divergence_free_field():
    """Uniform modulus and a projected field: symmetric equals conservative."""
    rng = np.random.default_rng(5)
    f = _wall_zero(rng).astype(np.float32)
    px, py, pz = project_vector_field(f[..., 0], f[..., 1], f[..., 2], *SPACING, 1e-10, 2000)
    u = np.stack((px, py, pz), axis=-1).astype(np.float64)
    mu = np.full(SHAPE, 3.0)
    faces = face_average_fields(mu)
    cons = stress_divergence(u, faces, SPACING)
    sym = stress_divergence(u, faces, SPACING, mu_cells=mu)
    inner = (slice(1, -1),) * 3  # away from the walls, where the projection holds
    assert np.abs((sym - cons)[inner]).max() < 1e-4 * np.abs(cons).max()


@pytest.mark.parametrize("symmetric", [False, True])
def test_operator_converges_at_second_order(symmetric):
    """Against the analytic divergence for smooth u and mu (by sympy)."""
    sp = pytest.importorskip("sympy")
    x, y, z = sp.symbols("x y z")
    coords = (x, y, z)
    mu = 1 + sp.Rational(1, 2) * sp.sin(2 * x + y) * sp.cos(z)
    u = [sp.sin(x) * sp.cos(2 * y + z), sp.cos(x + y) * sp.sin(z), sp.sin(x * y) + sp.cos(z)]
    exact = []
    for i in range(3):
        term = sum(sp.diff(mu * sp.diff(u[i], coords[j]), coords[j]) for j in range(3))
        if symmetric:
            term += sum(sp.diff(mu * sp.diff(u[j], coords[i]), coords[j]) for j in range(3))
        exact.append(sp.lambdify(coords, term, "numpy"))
    u_fn = [sp.lambdify(coords, c, "numpy") for c in u]
    mu_fn = sp.lambdify(coords, mu, "numpy")
    errors = []
    for n in (16, 32):
        h = 1.0 / n
        axes = [np.arange(n + 1) * h] * 3
        grid = np.meshgrid(*axes, indexing="ij")
        field = np.stack([f(*grid) for f in u_fn], axis=-1)
        # the modulus is smooth, so its exact face values are used
        faces = []
        for axis in range(3):
            shifted = [g.copy() for g in grid]
            shifted[axis] = shifted[axis] + 0.5 * h
            sl = [slice(None)] * 3
            sl[axis] = slice(None, -1)
            faces.append(mu_fn(*shifted)[tuple(sl)])
        cells = mu_fn(*grid) if symmetric else None
        div = stress_divergence(field, faces, (h, h, h), mu_cells=cells)
        inner = [g[1:-1, 1:-1, 1:-1] for g in grid]
        ref = np.stack([f(*inner) for f in exact], axis=-1)
        # the field is not zero on the outer layer, so with the symmetric form
        # the first layer of the result is not valid
        keep = (slice(1, -1),) * 3 if symmetric else (slice(None),) * 3
        errors.append(np.abs(div - ref)[keep].max())
    order = np.log2(errors[0] / errors[1])
    assert 1.8 < order < 2.2


@pytest.mark.parametrize("solver", ["numpy", "jax"])
def test_uniform_modulus_conservative_equals_local(solver):
    if solver == "jax" and not _HAS_JAX:
        pytest.skip("JAX not available")
    fn = shear_fdtd if solver == "numpy" else shear_fdtd_jax
    u_local = _run(fn, 2000.0)
    u_cons = _run(fn, 2000.0, mu_form="conservative")
    assert np.abs(u_cons - u_local).max() < 2e-5 * np.abs(u_local).max()


def test_uniform_modulus_symmetric_is_close_to_local_before_the_walls():
    """The symmetric form adds mu grad(div u), which is zero for a divergence-free field.

    The displacement stays close to divergence-free until the wave reaches
    the clamped walls, so the two forms agree until then.
    """
    n, steps, d, mu = 32, 40, 1e-3, 2000.0
    x, y, z = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
    c = n // 2
    blob = np.exp(-((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) / 5.0)
    force = [(1e3 * blob * (y - c)).astype(np.float32), (3e2 * blob).astype(np.float32), None]
    dt = 0.25 * d / (np.sqrt(mu / RHO) * np.sqrt(3.0))
    env = np.zeros(steps, np.float32)
    env[:8] = 1.0
    opts = {"env_t": env, "eta": 0.2, "poisson_tol": 1e-9, "poisson_max_iters": 3000}
    u_local, _ = shear_fdtd(*force, RHO, mu, d, d, d, dt, steps, opts=opts)
    opts["mu_form"] = "symmetric"
    u_sym, _ = shear_fdtd(*force, RHO, mu, d, d, d, dt, steps, opts=opts)
    assert np.abs(u_sym - u_local).max() < 0.02 * np.abs(u_local).max()


def test_forms_differ_for_a_layered_medium():
    mu = _mu_field(np.random.default_rng(2))
    u_local = _run(shear_fdtd, mu)
    u_cons = _run(shear_fdtd, mu, mu_form="conservative")
    u_arith = _run(shear_fdtd, mu, mu_form="conservative", face_average="arithmetic")
    scale = np.abs(u_local).max()
    assert np.abs(u_cons - u_local).max() > 1e-2 * scale
    assert np.abs(u_cons - u_arith).max() > 1e-4 * scale


@pytest.mark.parametrize("mu_form", ["conservative", "symmetric"])
def test_threads_and_slabs_do_not_change_the_result(mu_form):
    mu = _mu_field(np.random.default_rng(2))
    eta = 0.2 * (1.0 + np.random.default_rng(3).random(SHAPE).astype(np.float32))
    ref = _run(shear_fdtd, mu, eta=eta, mu_form=mu_form, n_threads=1)
    other = _run(shear_fdtd, mu, eta=eta, mu_form=mu_form, n_threads=3, slab_bytes=20000)
    np.testing.assert_array_equal(ref, other)


@needs_jax
@pytest.mark.parametrize("mu_form", ["conservative", "symmetric"])
@pytest.mark.parametrize("face_average", ["harmonic", "arithmetic"])
def test_jax_matches_numpy(mu_form, face_average):
    mu = _mu_field(np.random.default_rng(2))
    eta = 0.2 * (1.0 + np.random.default_rng(3).random(SHAPE).astype(np.float32))
    kw = {"eta": eta, "mu_form": mu_form, "face_average": face_average}
    u_np = _run(shear_fdtd, mu, **kw)
    u_jx = _run(shear_fdtd_jax, mu, **kw)
    assert np.abs(u_jx - u_np).max() < 5e-5 * np.abs(u_np).max()


@needs_jax
@pytest.mark.parametrize("mu_form", ["conservative", "symmetric"])
def test_jax_gradient_with_respect_to_mu_and_eta(mu_form):
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(4)
    mu0 = jnp.asarray(_mu_field(rng))
    eta0 = jnp.asarray(0.2 * (1.0 + rng.random(SHAPE)).astype(np.float32))
    weight = jnp.asarray(rng.standard_normal((*SHAPE, 3)).astype(np.float32))
    dt = 0.25 * min(SPACING) / (np.sqrt(float(mu0.max()) * 1.2 / RHO) * np.sqrt(3.0))
    env = np.zeros(N_STEPS, np.float32)
    env[:8] = 1.0

    def loss(mu, eta):
        opts = {"env_t": env, "eta": eta, "mu_form": mu_form, "projection": "numpy"}
        u, _ = shear_fdtd_jax(*_force(), RHO, mu, *SPACING, dt, N_STEPS, opts=opts)
        return jnp.sum(weight * u) * 1e9

    d_mu = jnp.asarray(rng.standard_normal(SHAPE).astype(np.float32)) * 50.0
    d_eta = jnp.asarray(rng.standard_normal(SHAPE).astype(np.float32)) * 0.01
    g_mu, g_eta = jax.grad(loss, argnums=(0, 1))(mu0, eta0)
    _, jvp = jax.jvp(loss, (mu0, eta0), (d_mu, d_eta))
    vjp = float(jnp.vdot(g_mu, d_mu) + jnp.vdot(g_eta, d_eta))
    assert vjp == pytest.approx(float(jvp), rel=5e-3)
    assert abs(float(jvp)) > 0.0


def test_option_errors():
    with pytest.raises(ValueError, match="mu_form"):
        _run(shear_fdtd, 2000.0, mu_form="flux")
    with pytest.raises(ValueError, match="face_average"):
        _run(shear_fdtd, 2000.0, mu_form="conservative", face_average="geometric")
    with pytest.raises(ValueError, match="stretched"):
        _run(shear_fdtd, 2000.0, mu_form="conservative", absorbing=4)
    # the damping-only layer is supported
    _run(shear_fdtd, 2000.0, mu_form="conservative", absorbing={"thickness": 4, "stretch": 1.0})
