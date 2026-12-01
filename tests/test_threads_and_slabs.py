"""The slab size and the number of threads must not change the result."""

import numpy as np
import pytest

from shearwave import solver
from shearwave.solver import poisson_cg, project_vector_field, shear_fdtd


@pytest.fixture
def case():
    rng = np.random.default_rng(3)
    shape = (22, 18, 20)
    n_steps = 12
    return {
        "bx": rng.standard_normal(shape).astype(np.float32),
        "by": rng.standard_normal(shape).astype(np.float32),
        "bz": None,
        "rho": (1000.0 * (1.0 + 0.1 * rng.random(shape))).astype(np.float32),
        "mu": (4000.0 * (1.0 + 0.3 * rng.random(shape))).astype(np.float32),
        "dX": 5e-4,
        "dY": 6e-4,
        "dZ": 7e-4,
        "dT": 1.5e-5,
        "n_steps": n_steps,
        "opts": {"env_t": np.hanning(n_steps).astype(np.float32), "eta": 0.4, "vel_damp": 0.02},
    }


def _run(case, **extra):
    kw = dict(case)
    kw["opts"] = {**case["opts"], **extra}
    return shear_fdtd(**kw)


def test_split_range_covers_range_once():
    for start, stop, parts in [(1, 105, 8), (0, 7, 16), (1, 2, 4), (3, 3, 2)]:
        ranges = solver._split_range(start, stop, parts)
        covered = [i for lo, hi in ranges for i in range(lo, hi)]
        assert covered == list(range(start, stop))


def test_small_grid_uses_one_thread():
    assert solver._resolve_threads(8, n_cells=1000) == 1


def test_default_is_one_thread(monkeypatch):
    monkeypatch.delenv("SHEARWAVE_NUM_THREADS", raising=False)
    assert solver._resolve_threads(None) == 1
    monkeypatch.setenv("SHEARWAVE_NUM_THREADS", "3")
    assert solver._resolve_threads(None) == 3


def test_minus_one_uses_up_to_eight_threads():
    assert 1 <= solver._resolve_threads(-1) <= 8


def test_large_grid_keeps_requested_threads():
    assert solver._resolve_threads(8, n_cells=10 * solver._MIN_CELLS_PER_THREAD) == 8


def test_shear_fdtd_independent_of_threads_and_slabs(case, monkeypatch):
    u_ref, v_ref = _run(case, n_threads=1)
    monkeypatch.setattr(solver, "_MIN_CELLS_PER_THREAD", 1)
    for n_threads, slab_bytes in [(3, None), (5, 1), (1, 1), (4, 40_000)]:
        u, v = _run(case, n_threads=n_threads, slab_bytes=slab_bytes)
        assert np.array_equal(u, u_ref)
        assert np.array_equal(v, v_ref)


def test_projection_independent_of_threads_and_slabs(case, monkeypatch):
    f = (case["bx"], case["by"], np.zeros_like(case["bx"]))
    h = (case["dX"], case["dY"], case["dZ"])
    ref = project_vector_field(*f, *h, 1e-6, 300, n_threads=1)
    mask = np.zeros(f[0].shape, dtype=np.float32)
    mask[1:-1, 1:-1, 1:-1] = 1.0
    phi_ref = poisson_cg(f[0], *h, mask, n_threads=1)
    monkeypatch.setattr(solver, "_MIN_CELLS_PER_THREAD", 1)
    out = project_vector_field(*f, *h, 1e-6, 300, n_threads=4)
    for a, b in zip(ref, out, strict=True):
        assert np.array_equal(a, b)
    for slab_bytes in (1, 20_000):
        phi = poisson_cg(f[0], *h, mask, n_threads=3, slab_bytes=slab_bytes)
        assert np.array_equal(phi, phi_ref)


def test_callback_arrays_are_not_reused(case):
    kept = []
    _run(case, n_threads=1)  # warm-up, no callback
    kw = dict(case)
    shear_fdtd(**kw, callback=lambda _it, u: kept.append(u))
    copies = []
    shear_fdtd(**kw, callback=lambda _it, u: copies.append(u.copy()))
    for a, b in zip(kept, copies, strict=True):
        assert np.array_equal(a, b)
