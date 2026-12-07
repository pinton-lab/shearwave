"""Opt-in absorbing layer of shear_fdtd and shear_fdtd_jax."""

import numpy as np
import pytest

from shearwave import absorbing_layer, shear_fdtd
from shearwave import solver as solver_module

SHAPE = (14, 12, 13)
N_STEPS = 24
H = (5e-4, 6e-4, 7e-4)
DT = 1.5e-5
LAYER = {"thickness": (4, 3, 3), "reflection": 1e-2}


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
    }


def _run_numpy(p, **extra):
    opts = {"eta": p["eta"], "env_t": p["env_t"], "initial_v": p["initial_v"], **extra}
    return shear_fdtd(p["bx"], p["by"], None, p["rho"], p["mu"], *H, DT, N_STEPS, opts=opts)


# ---------------------------------------------------------------- options


@pytest.mark.parametrize("off", [None, False, {"faces": []}, {"faces": {"x-": False}}])
def test_layer_off_is_bit_identical(off):
    p = _params()
    u0, v0 = _run_numpy(p, vel_damp=0.02)
    u1, v1 = _run_numpy(p, vel_damp=0.02, absorbing=off)
    assert np.array_equal(u0, u1)
    assert np.array_equal(v0, v1)


def test_absorbing_layer_damping_factor():
    shape, spacing, dt, c = (30, 24, 20), (1e-3, 1e-3, 2e-3), 1e-5, 2.0
    layer = absorbing_layer(
        shape, spacing, dt, c, {"thickness": 5, "reflection": 1e-3, "stretch": 1.0}
    )
    keep = layer["keep"]
    assert keep.shape == shape
    assert keep.dtype == np.float32
    assert layer["interior"] == (slice(5, 25), slice(5, 19), slice(5, 15))
    assert np.all(keep[layer["interior"]] == 1.0)
    assert np.all(keep <= 1.0)
    assert all(np.all(w == h) for w, h in zip(layer["widths"], spacing, strict=True))
    # quadratic ramp over five cells of 1 mm: sum(depth**2 * dx) = 2.2 mm
    sigma_max = c * np.log(1e3) / 2.2e-3
    assert np.isclose(keep[0, 12, 10], np.exp(-sigma_max * dt), rtol=1e-6)
    assert np.isclose(keep[2, 12, 10], np.exp(-sigma_max * dt * (3 / 5) ** 2), rtol=1e-6)
    # symmetric, and the rates add in the edges
    assert np.allclose(keep, keep[::-1])
    assert np.isclose(keep[0, 0, 10], keep[0, 12, 10] * keep[15, 0, 10], rtol=1e-6)
    # an explicit rate and vel_damp
    spec = {"thickness": 5, "sigma_max": 100.0, "profile": "linear"}
    keep = absorbing_layer(shape, spacing, dt, c, spec, vel_damp=0.1)["keep"]
    assert np.isclose(keep[15, 12, 10], 0.9)
    assert np.isclose(keep[0, 12, 10], 0.9 * np.exp(-100.0 * dt), rtol=1e-6)
    # reflection = 1 switches the damping off
    assert np.all(
        absorbing_layer(shape, spacing, dt, c, {"thickness": 5, "reflection": 1.0})["keep"] == 1.0
    )


def test_absorbing_layer_stretch():
    shape, spacing = (30, 24, 20), (1e-3, 1e-3, 2e-3)
    layer = absorbing_layer(
        shape, spacing, 1e-5, 2.0, {"thickness": 5, "stretch": 6.0, "faces": ["x-", "x+", "z+"]}
    )
    wx, wy, wz = layer["widths"]
    assert np.all(wx[5:-5] == 1e-3)
    assert np.isclose(wx[0], 6e-3)
    assert np.isclose(wx[-1], 6e-3)
    assert np.isclose(wx[3], 1e-3 * (1.0 + 5.0 * (2 / 5) ** 2))
    assert np.all(wy == 1e-3)
    assert np.all(wz[:15] == 2e-3)
    assert np.isclose(wz[-1], 12e-3)
    assert layer["interior"] == (slice(5, 25), slice(0, 24), slice(0, 15))
    # no layer: the regular grid
    off = absorbing_layer(shape, spacing, 1e-5, 2.0, None, vel_damp=0.1)
    assert np.all(off["keep"] == np.float32(0.9))
    assert off["interior"] == (slice(None),) * 3


def test_stretched_laplacian_is_exact_for_quadratics():
    width = 1e-3 * (1.0 + np.linspace(0.0, 4.0, 12) ** 2)
    x = np.cumsum(width) - 0.5 * width
    ((c_plus, c_minus),) = solver_module._stretched_laplacian_coefficients([width])
    u = 3.0 * x**2 - 2.0 * x + 1.0
    second = c_plus * (u[2:] - u[1:-1]) - c_minus * (u[1:-1] - u[:-2])
    assert np.allclose(second, 6.0, rtol=1e-4)
    ((c_plus, c_minus),) = solver_module._stretched_laplacian_coefficients([np.full(8, 2e-3)])
    assert np.allclose(c_plus, 1.0 / 4e-6)
    assert np.allclose(c_minus, 1.0 / 4e-6)


def test_faces_and_thickness_per_axis():
    shape = (30, 24, 20)
    spec = {"thickness": (6, 4, 3), "faces": ["x+", "z-"]}
    keep = absorbing_layer(shape, (1e-3,) * 3, 1e-5, 2.0, spec)["keep"]
    assert np.all(keep[:24, :, 3:] == 1.0)
    assert np.all(keep[24:, :, :] < 1.0)
    assert np.all(keep[:, :, :3] < 1.0)
    spec_dict = {"thickness": (6, 4, 3), "faces": {"x+": True, "z-": True, "y-": False}}
    assert np.array_equal(keep, absorbing_layer(shape, (1e-3,) * 3, 1e-5, 2.0, spec_dict)["keep"])
    assert np.all(
        absorbing_layer(shape, (1e-3,) * 3, 1e-5, 2.0, 5)["keep"][5:-5, 5:-5, 5:-5] == 1.0
    )


@pytest.mark.parametrize("profile", ["linear", "quadratic", "cubic", "cosine", 1.5])
@pytest.mark.parametrize("stretch", [1.0, 8.0])
def test_profiles_have_the_requested_round_trip_decay(profile, stretch):
    n, thick, dx, dt, c, r = 80, 20, 1e-3, 1e-5, 2.0, 1e-3
    spec = {
        "thickness": thick,
        "faces": "x+",
        "profile": profile,
        "reflection": r,
        "stretch": stretch,
    }
    layer = absorbing_layer((n, 8, 8), (dx,) * 3, dt, c, spec)
    sigma = -np.log(layer["keep"][:, 4, 4].astype(np.float64)) / dt
    assert np.all(np.diff(sigma[n - thick - 1 :]) > 0.0)
    round_trip = np.exp(-np.sum(sigma * layer["widths"][0]) / c)
    assert np.isclose(np.log(round_trip), np.log(r), rtol=1e-3)


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({"thickness": 0}, ValueError),
        ({"thickness": 7}, ValueError),  # two layers of 7 do not fit in 12 voxels
        ({"faces": ["w+"]}, ValueError),
        ({"profile": "gaussian"}, ValueError),
        ({"profile": -1.0}, ValueError),
        ({"reflection": 1.5}, ValueError),
        ({"stretch": 0.5}, ValueError),
        ({"depth": 3}, ValueError),
        ("on", TypeError),
    ],
)
def test_invalid_options(spec, error):
    with pytest.raises(error):
        _run_numpy(_params(), absorbing=spec)


def test_reproject_every_is_refused_with_stretching():
    with pytest.raises(ValueError, match="reproject_every"):
        _run_numpy(_params(), absorbing=LAYER, reproject_every=4)
    _run_numpy(_params(), absorbing={**LAYER, "stretch": 1.0}, reproject_every=4)


def test_result_does_not_depend_on_threads_or_slabs(monkeypatch):
    p = _params()
    ref = _run_numpy(p, vel_damp=0.02, absorbing=LAYER)
    monkeypatch.setattr(solver_module, "_MIN_CELLS_PER_THREAD", 1)
    for n_threads, slab_bytes in ((3, None), (2, 4096), (1, 2048)):
        out = _run_numpy(
            p, vel_damp=0.02, absorbing=LAYER, n_threads=n_threads, slab_bytes=slab_bytes
        )
        assert np.array_equal(ref[0], out[0])
        assert np.array_equal(ref[1], out[1])


def test_damping_matches_the_formula():
    """One step of the damping is u_curr + keep * (u_next - u_curr)."""
    p = _params()
    opts = {"eta": p["eta"], "initial_v": p["initial_v"], "env_t": np.ones(1, np.float32)}
    args = (p["bx"], p["by"], None, p["rho"], p["mu"], *H, DT, 1)
    u_plain, _ = shear_fdtd(*args, opts=opts)
    spec = {**LAYER, "stretch": 1.0}
    u_layer, _ = shear_fdtd(*args, opts={**opts, "vel_damp": 0.03, "absorbing": spec})
    c_ref = float(np.sqrt(np.mean(p["mu"] / p["rho"], dtype=np.float64)))
    keep = absorbing_layer(SHAPE, H, DT, c_ref, spec, vel_damp=0.03)["keep"]
    # u_curr is zero at the first step
    assert np.allclose(u_layer, keep[..., None] * u_plain, rtol=1e-5, atol=0.0)


# ---------------------------------------------------------------- physics


def _plane_pulse(nx, absorbing):
    """u_z pulse travelling along x between clamped y and z walls."""
    ny = nz = 24
    dx, dt, mu, rho = 1e-3, 1e-4, 4000.0, 1000.0  # c = 2 m/s, CFL 0.2
    x = np.arange(nx) - (nx - 1) / 2.0
    u0 = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    u0[..., 2] = (1e-6 * np.exp(-((x / 3.0) ** 2)))[:, None, None]
    opts = {"initial_u": u0, "env_t": np.zeros(400, np.float32)}
    if absorbing is not None:
        opts["absorbing"] = absorbing
    frames = []
    shear_fdtd(
        np.zeros((nx, ny, nz), np.float32),
        None,
        None,
        rho,
        mu,
        dx,
        dx,
        dx,
        dt,
        400,
        opts=opts,
        callback=lambda it, u: frames.append(u[..., 2].copy()) if it % 20 == 19 else None,
    )
    return np.stack(frames)


def test_layer_removes_the_wall_reflection():
    core = 40
    ref = _plane_pulse(3 * core + 40, None)  # walls out of reach in 400 steps
    lo = (ref.shape[1] - core) // 2
    ref = ref[:, lo : lo + core]

    def error(nx, absorbing):
        out = _plane_pulse(nx, absorbing)
        lo = (nx - core) // 2
        return np.linalg.norm(out[:, lo : lo + core] - ref) / np.linalg.norm(ref)

    faces = ["x-", "x+"]
    clamped = error(core + 40, None)
    layer = error(core + 40, {"thickness": 20, "faces": faces})
    damping_only = error(core + 40, {"thickness": 20, "faces": faces, "stretch": 1.0})
    assert error(core, None) > 0.5
    assert clamped > 0.2
    assert layer < 0.02
    assert layer < 0.1 * clamped
    assert damping_only < 0.5 * clamped


# ---------------------------------------------------------------- JAX

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from shearwave import shear_fdtd_jax  # noqa: E402

WEIGHT = np.random.default_rng(5).standard_normal((*SHAPE, 3)).astype(np.float32)


def _loss(params, **extra_opts):
    opts = {
        "eta": params["eta"],
        "initial_v": params["initial_v"],
        "env_t": params["env_t"],
        "vel_damp": 0.02,
        "poisson_max_iters": 500,
        "poisson_tol": 1e-6,
        "absorbing": LAYER,
        **extra_opts,
    }
    u, v = shear_fdtd_jax(
        params["bx"], params["by"], None, params["rho"], params["mu"], *H, DT, N_STEPS, opts=opts
    )
    return jnp.sum(WEIGHT * u) * 1e6 + jnp.sum(WEIGHT * v) * 1e3


def _directions(params):
    rng = np.random.default_rng(23)
    directions = {
        k: (rng.standard_normal(np.shape(v)) * np.abs(v).mean()).astype(np.float32)
        for k, v in params.items()
    }
    # smooth force directions keep a solenoidal part of the order of the force
    directions["bx"] = np.roll(params["bx"], 3, axis=1)
    directions["by"] = np.roll(params["by"], -2, axis=2)
    return directions


def test_jax_layer_off_is_bit_identical():
    p = _params()
    opts = {"eta": p["eta"], "env_t": p["env_t"], "initial_v": p["initial_v"], "vel_damp": 0.02}
    args = (p["bx"], p["by"], None, p["rho"], p["mu"], *H, DT, N_STEPS)
    u0, v0 = shear_fdtd_jax(*args, opts=opts)
    u1, v1 = shear_fdtd_jax(*args, opts={**opts, "absorbing": None})
    assert np.array_equal(u0, u1)
    assert np.array_equal(v0, v1)


@pytest.mark.parametrize(
    "spec", [LAYER, {"thickness": 3, "faces": ["x+", "y-"], "profile": "cosine", "sigma_max": 3e3}]
)
def test_jax_matches_numpy(spec):
    p = _params()
    u_np, v_np = _run_numpy(p, vel_damp=0.02, absorbing=spec)
    opts = {
        "eta": p["eta"],
        "env_t": p["env_t"],
        "initial_v": p["initial_v"],
        "vel_damp": 0.02,
        "absorbing": spec,
    }
    u_jx, v_jx = shear_fdtd_jax(
        p["bx"], p["by"], None, p["rho"], p["mu"], *H, DT, N_STEPS, opts=opts
    )
    assert np.allclose(u_jx, u_np, rtol=0.0, atol=2e-5 * np.abs(u_np).max())
    assert np.allclose(v_jx, v_np, rtol=0.0, atol=2e-4 * np.abs(v_np).max())
    # the layer does something
    u_off, _ = _run_numpy(p, vel_damp=0.02)
    assert np.abs(u_np - u_off).max() > 1e-2 * np.abs(u_off).max()


@pytest.mark.parametrize(
    "extra", [{}, {"absorbing": {**LAYER, "c_ref": 2.0}}, {"checkpoint_every": 8}]
)
def test_reverse_mode_matches_forward_mode_with_layer(extra):
    """Dot-product test: <grad, d> from reverse mode equals the forward-mode derivative along d."""
    params = {k: jnp.asarray(v) for k, v in _params().items()}
    grads = jax.grad(lambda p: _loss(p, **extra))(params)
    for name, direction in _directions(_params()).items():
        tangent = {k: jnp.zeros_like(v) for k, v in params.items()}
        tangent[name] = jnp.asarray(direction)
        _, jvp = jax.jvp(lambda p: _loss(p, **extra), (params,), (tangent,))
        vjp = jnp.sum(grads[name] * direction)
        assert np.isfinite(float(vjp))
        assert abs(float(vjp) - float(jvp)) <= 2e-3 * abs(float(jvp)) + 1e-6, name


@pytest.mark.parametrize("name", ["bx", "mu", "rho", "eta", "env_t", "initial_v"])
def test_gradient_matches_finite_difference_with_layer(name):
    base = _params()
    params = {k: jnp.asarray(v) for k, v in base.items()}
    direction = _directions(base)[name]
    predicted = float(jnp.sum(jax.grad(_loss)(params)[name] * direction))
    eps = 2e-2

    def shifted(sign):
        p = dict(base)
        p[name] = (base[name] + sign * eps * direction).astype(np.float32)
        return float(_loss({k: jnp.asarray(v) for k, v in p.items()}, projection="jax"))

    finite = (shifted(1.0) - shifted(-1.0)) / (2.0 * eps)
    assert abs(predicted - finite) <= 3e-2 * abs(finite) + 1e-4


def test_gradient_with_respect_to_layer_strength():
    params = {k: jnp.asarray(v) for k, v in _params().items()}

    def loss(sigma_max):
        return _loss(params, absorbing={"thickness": (4, 3, 3), "sigma_max": sigma_max})

    grad = float(jax.grad(loss)(3e3))
    finite = (float(loss(3.3e3)) - float(loss(2.7e3))) / 6e2
    assert grad != 0.0
    assert abs(grad - finite) <= 3e-2 * abs(finite)
