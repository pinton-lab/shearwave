"""Sequenced separable forces: f(x, t) = sum_k P[b_k](x) env_k(t)."""

import numpy as np
import pytest

from shearwave import shear_fdtd
from shearwave.solver import _HAS_JAX, shear_fdtd_jax

SHAPE = (20, 18, 16)
DX = 1e-3
RHO, MU, ETA = 1000.0, 2000.0, 0.3
DT = 0.3 * DX / (np.sqrt(MU / RHO) * np.sqrt(3.0))
N_STEPS = 60
K = 3

needs_jax = pytest.mark.skipif(not _HAS_JAX, reason="JAX not available")


def _patterns(rng=None):
    rng = rng or np.random.default_rng(1)
    x, y, z = np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij")
    stack = np.zeros((3, K, *SHAPE), np.float32)
    for k in range(K):
        centre = np.array(SHAPE) / 2 + rng.uniform(-3, 3, 3)
        blob = np.exp(-((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2) / 6.0)
        stack[:, k] = rng.uniform(-1, 1, 3)[:, None, None, None] * 1e3 * blob
    return stack


def _envelopes(*, overlap=False):
    env = np.zeros((K, N_STEPS), np.float32)
    env[0, 0:10] = 1.0
    env[1, 15:25] = 0.7
    env[2, 30:45] = np.hanning(15)
    if overlap:
        env[1, 5:25] = 0.7
    return env


def _opts(env, **kw):
    return {"env_t": env, "eta": ETA, "vel_damp": 0.01, "poisson_tol": 1e-7, **kw}


def _numpy(b, env, **kw):
    return shear_fdtd(b[0], b[1], b[2], RHO, MU, DX, DX, DX, DT, N_STEPS, opts=_opts(env, **kw))


def test_one_pattern_equals_separable_run():
    b, env = _patterns(), _envelopes()
    u_seq, v_seq = _numpy(b[:, :1], env[:1])
    u_ref, v_ref = shear_fdtd(
        b[0, 0], b[1, 0], b[2, 0], RHO, MU, DX, DX, DX, DT, N_STEPS, opts=_opts(env[0])
    )
    np.testing.assert_array_equal(u_seq, u_ref)
    np.testing.assert_array_equal(v_seq, v_ref)


@pytest.mark.parametrize("overlap", [False, True])
def test_linearity_numpy(overlap):
    b, env = _patterns(), _envelopes(overlap=overlap)
    u_seq, _ = _numpy(b, env)
    u_sum = sum(
        shear_fdtd(b[0, k], b[1, k], b[2, k], RHO, MU, DX, DX, DX, DT, N_STEPS, opts=_opts(env[k]))[
            0
        ].astype(np.float64)
        for k in range(K)
    )
    assert np.abs(u_seq - u_sum).max() < 2e-5 * np.abs(u_sum).max()


def test_threads_do_not_change_the_result():
    b, env = _patterns(), _envelopes(overlap=True)
    u1, _ = _numpy(b, env, n_threads=1)
    u3, _ = _numpy(b, env, n_threads=3)
    np.testing.assert_array_equal(u1, u3)


def test_missing_components_and_shape_errors():
    b, env = _patterns(), _envelopes()
    u_a, _ = shear_fdtd(b[0], None, None, RHO, MU, DX, DX, DX, DT, N_STEPS, opts=_opts(env))
    u_b, _ = shear_fdtd(b[0], 0 * b[1], 0 * b[2], RHO, MU, DX, DX, DX, DT, N_STEPS, opts=_opts(env))
    np.testing.assert_array_equal(u_a, u_b)
    with pytest.raises(ValueError, match="K, nx, ny, nz"):
        shear_fdtd(b[0], b[1, :2], None, RHO, MU, DX, DX, DX, DT, N_STEPS, opts=_opts(env))
    with pytest.raises(ValueError, match="steps per pattern"):
        shear_fdtd(b[0], None, None, RHO, MU, DX, DX, DX, DT, N_STEPS, opts=_opts(env[:, :-1]))


@needs_jax
@pytest.mark.parametrize("overlap", [False, True])
def test_jax_matches_numpy(overlap):
    b, env = _patterns(), _envelopes(overlap=overlap)
    u_np, v_np = _numpy(b, env)
    u_jx, v_jx = shear_fdtd_jax(b[0], b[1], b[2], RHO, MU, DX, DX, DX, DT, N_STEPS, opts=_opts(env))
    assert np.abs(u_jx - u_np).max() < 2e-5 * np.abs(u_np).max()
    assert np.abs(v_jx - v_np).max() < 2e-4 * np.abs(v_np).max()


@needs_jax
def test_jax_active_table_equals_dense_sum():
    """The table of active patterns gives the same result as the full sum."""
    import jax

    b, env = _patterns(), _envelopes()
    args = (b[0], b[1], b[2], RHO, MU, DX, DX, DX, DT, N_STEPS)
    u_table, _ = shear_fdtd_jax(*args, opts=_opts(env, projection="jax"))
    # a traced envelope takes the dense path
    u_dense = jax.jit(lambda e: shear_fdtd_jax(*args, opts=_opts(e, projection="jax"))[0])(env)
    assert np.abs(u_table - np.asarray(u_dense)).max() < 1e-5 * np.abs(u_table).max()


@needs_jax
@pytest.mark.parametrize("frames", [[20, 40, 60], [7, 20, 33, 46, 50], [60], [12]])
def test_jax_frames(frames):
    b, env = _patterns(), _envelopes(overlap=True)
    args = (b[0], b[1], b[2], RHO, MU, DX, DX, DX, DT)
    u, v, out = shear_fdtd_jax(*args, N_STEPS, opts=_opts(env), frames=frames)
    u_ref, v_ref = shear_fdtd_jax(*args, N_STEPS, opts=_opts(env))
    assert out.shape == (len(frames), *SHAPE, 3)
    scale = np.abs(u_ref).max()
    assert np.abs(u - u_ref).max() < 1e-6 * scale
    assert np.abs(v - v_ref).max() < 1e-5 * np.abs(v_ref).max()
    for i, n in enumerate(frames):
        u_n, _ = shear_fdtd_jax(*args, n, opts=_opts(env[:, :n]))
        assert np.abs(out[i] - u_n).max() < 1e-6 * scale


@needs_jax
def test_jax_frames_errors_and_single_envelope():
    b, env = _patterns(), _envelopes()
    args = (b[0, 0], b[1, 0], b[2, 0], RHO, MU, DX, DX, DX, DT, N_STEPS)
    for bad in ([0, 10], [10, 10], [61], []):
        with pytest.raises(ValueError, match="frames"):
            shear_fdtd_jax(*args, opts=_opts(env[0]), frames=bad)
    with pytest.raises(ValueError, match="frames"):
        shear_fdtd_jax(*args, opts=_opts(env[0]), frames=[10], snapshot_stride=10)
    # frames also work with a single envelope, and are returned in time order
    _, _, out = shear_fdtd_jax(*args, opts=_opts(env[0]), frames=[40, 20])
    _, _, snaps = shear_fdtd_jax(*args, opts=_opts(env[0]), snapshot_stride=20)
    np.testing.assert_allclose(out, snaps[:2], rtol=0, atol=1e-6 * np.abs(snaps).max())


@needs_jax
@pytest.mark.parametrize("checkpoint", [None, 5])
def test_jax_gradients(checkpoint):
    """Dot-product and finite-difference tests for patterns and envelopes."""
    import jax
    import jax.numpy as jnp

    b, env = _patterns(), _envelopes(overlap=True)
    rng = np.random.default_rng(3)
    weight = jnp.asarray(rng.standard_normal((2, *SHAPE, 3)).astype(np.float32))
    frames = [25, 60]

    def loss(bx, env_in):
        opts = _opts(env_in, projection="jax", checkpoint_every=checkpoint)
        args = (bx, b[1], b[2], RHO, MU, DX, DX, DX, DT, N_STEPS)
        _, _, out = shear_fdtd_jax(*args, opts=opts, frames=frames)
        return jnp.sum(weight * out) * 1e6

    bx0, env0 = jnp.asarray(b[0]), jnp.asarray(env)
    g_b, g_e = jax.grad(loss, argnums=(0, 1))(bx0, env0)
    d_b = jnp.asarray(rng.standard_normal(b[0].shape).astype(np.float32)) * 1e3
    d_e = jnp.asarray(rng.standard_normal(env.shape).astype(np.float32))
    # dot-product test: <grad, d> equals the directional derivative (JVP)
    _, jvp = jax.jvp(loss, (bx0, env0), (d_b, d_e))
    vjp = float(jnp.vdot(g_b, d_b) + jnp.vdot(g_e, d_e))
    assert vjp == pytest.approx(float(jvp), rel=2e-3)
    # finite differences; the loss is linear in the patterns and in the envelopes separately
    for direction in ((d_b, 0 * d_e), (0 * d_b, d_e)):
        _, lin = jax.jvp(loss, (bx0, env0), direction)
        fd = float(loss(bx0 + direction[0], env0 + direction[1]) - loss(bx0, env0))
        assert fd == pytest.approx(float(lin), rel=5e-3)
    # the gradient with respect to an envelope entry that is zero is not zero
    assert float(jnp.abs(g_e[1, 0])) > 0.0
