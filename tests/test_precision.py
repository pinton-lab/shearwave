"""opts["precision"] and opts["projection_precision"]."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from shearwave import shear_fdtd
from shearwave.solver import _HAS_JAX, divergence_center, project_vector_field, shear_fdtd_jax

needs_jax = pytest.mark.skipif(not _HAS_JAX, reason="JAX not available")

N = 20
DX = 1e-3
RHO, MU = 1000.0, 2000.0


def _force():
    grid = np.meshgrid(*(np.arange(N) - 9.5,) * 3, indexing="ij")
    blob = np.exp(-((grid[0] - 1) ** 2 + (grid[1] + 2) ** 2 + grid[2] ** 2) / 6.0)
    return (1e3 * blob).astype(np.float32), (-4e2 * blob).astype(np.float32), None


def _run(solver=shear_fdtd, n_steps=60, **opts):
    dt = 0.3 * DX / (np.sqrt(MU / RHO) * np.sqrt(3.0))
    env = np.zeros(n_steps, np.float32)
    env[:10] = 1.0
    opts = {"env_t": env, "eta": 0.2, "vel_damp": 0.01, **opts}
    return solver(*_force(), RHO, MU, DX, DX, DX, dt, n_steps, opts=opts)


def _sphere():
    grid = np.meshgrid(*(np.arange(N) - 9.5,) * 3, indexing="ij")
    return sum(g**2 for g in grid) <= 6.5**2


CASES = {
    "plain": {},
    "conservative": {"mu_form": "conservative"},
    "symmetric": {"mu_form": "symmetric"},
    "absorbing": {"absorbing": {"thickness": 4, "stretch": 2.0}},
    "slip domain": {"domain": _sphere(), "domain_bc": "slip"},
    "acc": {"domain": _sphere(), "incompressible": "acc"},
}


@pytest.mark.parametrize("case", list(CASES))
def test_double_stepping_matches_single(case):
    u32, v32 = _run(**CASES[case])
    u64, v64 = _run(precision="double", **CASES[case])
    assert u32.dtype == np.float32
    assert u64.dtype == np.float64
    assert v64.dtype == np.float64
    diff = np.abs(u64 - u32).max() / np.abs(u64).max()
    assert 0.0 < diff < 2e-4


def test_double_projection_with_single_stepping():
    u_ref, _ = _run()
    u_mix, _ = _run(projection_precision="double")
    u64, _ = _run(precision="double")
    assert u_mix.dtype == np.float32
    assert np.abs(u_mix - u_ref).max() < 1e-4 * np.abs(u_ref).max()
    # the mixed run is closer to the double run than the single run is
    assert np.abs(u_mix - u64).max() <= np.abs(u_ref - u64).max()


def test_projection_in_double_leaves_less_divergence():
    fx, fy, _ = _force()
    zero = np.zeros_like(fx)
    out = {}
    for dtype in (np.float32, np.float64):
        f = [a.astype(dtype) for a in (fx, fy, zero)]
        p = project_vector_field(*f, DX, DX, DX, 1e-12, 2000, dtype=dtype)
        assert p[0].dtype == dtype
        div = divergence_center(*[a.astype(np.float64) for a in p], DX, DX, DX)[2:-2, 2:-2, 2:-2]
        out[dtype] = np.linalg.norm(div) * DX / np.linalg.norm(fx)
    assert out[np.float64] < 1e-3 * out[np.float32]


def test_threads_agree_in_double():
    a, _ = _run(precision="double")
    b, _ = _run(precision="double", n_threads=3, slab_bytes=30000)
    np.testing.assert_array_equal(a, b)


def test_option_errors():
    with pytest.raises(ValueError, match="precision"):
        _run(precision="quad")
    with pytest.raises(ValueError, match="projection_precision"):
        _run(projection_precision="half")
    with pytest.raises(ValueError, match="projection_precision"):
        _run(precision="double", projection_precision="single")


@needs_jax
def test_jax_double_needs_x64():
    import jax

    if jax.config.jax_enable_x64:
        pytest.skip("64-bit JAX is enabled in this session")
    with pytest.raises(ValueError, match="jax_enable_x64"):
        _run(shear_fdtd_jax, precision="double")
    u, _ = _run(shear_fdtd_jax, projection_precision="double")
    assert u.dtype == np.float32


@needs_jax
def test_jax_double_matches_numpy_double():
    """Runs in a subprocess, because 64-bit JAX must be enabled before any array exists."""
    code = textwrap.dedent(
        """
        import sys
        sys.path.insert(0, "tests")
        import numpy as np
        import jax
        from test_precision import CASES, _run
        from shearwave import shear_fdtd
        from shearwave.solver import shear_fdtd_jax
        assert jax.config.jax_enable_x64
        for name, case in CASES.items():
            for projection in ("numpy", "jax"):
                kw = {"precision": "double", "poisson_tol": 1e-12, "poisson_max_iters": 2000}
                kw.update(case, projection_tol=1e-12)
                u_np, _ = _run(**kw)
                u_jx, _ = _run(shear_fdtd_jax, projection=projection, **kw)
                assert u_jx.dtype == np.float64, name
                err = np.abs(u_jx - u_np).max() / np.abs(u_np).max()
                assert err < 1e-8, (name, projection, err)
        u32, _ = _run(shear_fdtd_jax)
        assert u32.dtype == np.float32
        print("ok")
        """
    )
    env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "ok" in result.stdout
