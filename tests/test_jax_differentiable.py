"""Gradients of shear_fdtd_jax: reverse mode against forward mode and finite differences."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from shearwave.solver import shear_fdtd, shear_fdtd_jax  # noqa: E402

SHAPE = (14, 12, 13)
N_STEPS = 24
H = (5e-4, 6e-4, 7e-4)
DT = 1.5e-5


def _params():
    rng = np.random.default_rng(11)
    x, y, z = np.meshgrid(*(np.arange(n) - n / 2 for n in SHAPE), indexing="ij")
    blob = np.exp(-(x**2 + y**2 + z**2) / 6.0).astype(np.float32)
    return {
        "bx": 2.0e4 * blob,
        "by": 0.5e4 * np.roll(blob, 2, axis=0),
        "mu": (4000.0 * (1.0 + 0.3 * rng.random(SHAPE))).astype(np.float32),
        "rho": (1000.0 * (1.0 + 0.1 * rng.random(SHAPE))).astype(np.float32),
        "eta": (0.3 + 0.3 * rng.random(SHAPE)).astype(np.float32),
        "env_t": np.hanning(N_STEPS).astype(np.float32),
        "initial_v": (1e-3 * rng.standard_normal((*SHAPE, 3))).astype(np.float32),
        "vel_damp": np.float32(0.02),
    }


WEIGHT = np.random.default_rng(5).standard_normal((*SHAPE, 3)).astype(np.float32)


def _loss(params, *, time_dependent=False, **extra_opts):
    opts = {
        "eta": params["eta"],
        "vel_damp": params["vel_damp"],
        "initial_v": params["initial_v"],
        "poisson_max_iters": 500,
        "poisson_tol": 1e-6,
        **extra_opts,
    }
    bx, by = params["bx"], params["by"]
    if time_dependent:
        env = params["env_t"]
        bx = bx[..., None] * env
        by = by[..., None] * env
    else:
        opts["env_t"] = params["env_t"]
    out = shear_fdtd_jax(bx, by, None, params["rho"], params["mu"], *H, DT, N_STEPS, opts=opts)
    u, v = out[0], out[1]
    # scaled so that the loss is of order one
    return jnp.sum(WEIGHT * u) * 1e6 + jnp.sum(WEIGHT * v) * 1e3


def _directions(params):
    rng = np.random.default_rng(23)
    directions = {
        k: (rng.standard_normal(np.shape(v)) * np.abs(v).mean()).astype(np.float32)
        for k, v in params.items()
    }
    # A random force direction is almost entirely removed by the projection,
    # which leaves a derivative at the level of the CG tolerance.  A smooth
    # direction keeps a solenoidal part of the same order as the force.
    directions["bx"] = np.roll(params["bx"], 3, axis=1)
    directions["by"] = np.roll(params["by"], -2, axis=2)
    return directions


@pytest.mark.parametrize("time_dependent", [False, True])
def test_reverse_mode_matches_forward_mode(time_dependent):
    params = {k: jnp.asarray(v) for k, v in _params().items()}
    grads = jax.grad(lambda p: _loss(p, time_dependent=time_dependent))(params)
    directions = _directions(_params())
    for name, direction in directions.items():
        tangent = {k: jnp.zeros_like(v) for k, v in params.items()}
        tangent[name] = jnp.asarray(direction)
        _, jvp = jax.jvp(lambda p: _loss(p, time_dependent=time_dependent), (params,), (tangent,))
        vjp = jnp.sum(grads[name] * direction)
        assert np.isfinite(float(vjp))
        assert abs(float(vjp) - float(jvp)) <= 2e-3 * abs(float(jvp)) + 1e-6, name


@pytest.mark.parametrize("name", ["bx", "mu", "rho", "eta", "env_t", "initial_v", "vel_damp"])
def test_gradient_matches_finite_difference(name):
    base = _params()
    params = {k: jnp.asarray(v) for k, v in base.items()}
    direction = _directions(base)[name]
    grad = jax.grad(_loss)(params)[name]
    predicted = float(jnp.sum(grad * direction))
    eps = 2e-2

    def shifted(sign):
        p = dict(base)
        p[name] = (base[name] + sign * eps * direction).astype(np.float32)
        return float(_loss({k: jnp.asarray(v) for k, v in p.items()}, projection="jax"))

    finite = (shifted(1.0) - shifted(-1.0)) / (2.0 * eps)
    assert abs(predicted - finite) <= 3e-2 * abs(finite) + 1e-4


def test_gradient_is_nonzero_through_projection():
    params = {k: jnp.asarray(v) for k, v in _params().items()}
    g_proj = jax.grad(_loss)(params)["bx"]
    g_none = jax.grad(lambda p: _loss(p, projection="none"))(params)["bx"]
    assert float(jnp.abs(g_proj).max()) > 0.0
    assert not np.allclose(np.asarray(g_proj), np.asarray(g_none), rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("checkpoint_every", [5, 8, 24])
def test_checkpointed_gradient_matches(checkpoint_every):
    params = {k: jnp.asarray(v) for k, v in _params().items()}
    ref = jax.grad(_loss)(params)
    val_ref = _loss(params)
    val = _loss(params, checkpoint_every=checkpoint_every)
    assert np.allclose(float(val), float(val_ref), rtol=1e-5)
    out = jax.grad(lambda p: _loss(p, checkpoint_every=checkpoint_every))(params)
    for name in ref:
        a, b = np.asarray(ref[name]), np.asarray(out[name])
        assert np.allclose(a, b, rtol=2e-3, atol=2e-4 * np.abs(a).max()), name


def test_snapshot_gradient_with_and_without_checkpoint():
    params = {k: jnp.asarray(v) for k, v in _params().items()}

    def loss(p, **extra):
        opts = {"eta": p["eta"], "vel_damp": p["vel_damp"], "env_t": p["env_t"], **extra}
        _u, _v, snaps = shear_fdtd_jax(
            p["bx"], p["by"], None, p["rho"], p["mu"], *H, DT, N_STEPS, opts=opts, snapshot_stride=6
        )
        return jnp.sum(WEIGHT * snaps) * 1e6

    g0 = jax.grad(loss)(params)
    g1 = jax.grad(lambda p: loss(p, checkpoint_every=6))(params)
    for name in ("mu", "bx", "eta"):
        a, b = np.asarray(g0[name]), np.asarray(g1[name])
        assert np.abs(a).max() > 0.0
        assert np.allclose(a, b, rtol=2e-3, atol=2e-4 * np.abs(a).max()), name


def test_untraced_call_is_unchanged_and_returns_numpy():
    base = _params()
    opts = {"eta": base["eta"], "vel_damp": 0.02, "env_t": base["env_t"]}
    args = (base["bx"], base["by"], None, base["rho"], base["mu"], *H, DT, N_STEPS)
    u_jax, v_jax = shear_fdtd_jax(*args, opts=opts)
    assert isinstance(u_jax, np.ndarray)
    assert isinstance(v_jax, np.ndarray)
    u_np, _ = shear_fdtd(*args, opts=opts)
    assert np.max(np.abs(u_np - u_jax)) < 1e-3 * np.max(np.abs(u_np))


def test_gradient_under_outer_jit():
    params = {k: jnp.asarray(v) for k, v in _params().items()}
    g_ref = jax.grad(_loss)(params)["mu"]
    g_jit = jax.jit(jax.grad(_loss))(params)["mu"]
    assert np.allclose(
        np.asarray(g_ref), np.asarray(g_jit), rtol=2e-3, atol=2e-4 * float(jnp.abs(g_ref).max())
    )
