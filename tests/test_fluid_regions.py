"""Fluid regions as cells of zero shear modulus with the projection of the acceleration."""

import numpy as np

from shearwave import DomainProjector, shear_fdtd
from shearwave.solver import _face_coefficients

N = 20
DX = 1e-3
RHO, MU = 1000.0, 2000.0


def _layer_run(mode, n_steps=60):
    fluid = np.zeros((N, N, N), bool)
    fluid[:, :, 11:14] = True
    mu = np.where(fluid, 0.0, MU).astype(np.float32)
    grid = np.meshgrid(*(np.arange(N),) * 3, indexing="ij")
    push = 1e3 * np.exp(-((grid[0] - 9.5) ** 2 + (grid[1] - 9.5) ** 2 + (grid[2] - 6) ** 2) / 6.0)
    dt = 0.3 * DX / (np.sqrt(MU / RHO) * np.sqrt(3.0))
    env = np.zeros(n_steps, np.float32)
    env[:10] = 1.0
    opts = {"env_t": env, "mu_form": "conservative", "incompressible": mode}
    u = shear_fdtd(None, None, push.astype(np.float32), RHO, mu, DX, DX, DX, dt, n_steps, opts)[0]
    return u, fluid


def test_no_shear_stress_on_the_faces_of_a_fluid_cell():
    mu = np.full((N, N, N), MU)
    mu[:, :, 11:14] = 0.0
    faces, _ = _face_coefficients(mu, "harmonic", symmetric=False, domain=None)
    assert np.isfinite(faces[2]).all()
    assert np.abs(faces[2][:, :, 10:14]).max() == 0.0  # faces of the fluid cells along z
    assert faces[2][5, 5, 5] == MU


def test_fluid_layer_with_acc_is_finite_and_divergence_free():
    u, fluid = _layer_run("acc")
    assert np.isfinite(u).all()
    proj = DomainProjector((N, N, N), (DX, DX, DX))
    u64 = u.astype(np.float64)
    assert np.linalg.norm(proj.div(u64)) * DX < 1e-3 * np.linalg.norm(u64)
    above = np.zeros_like(fluid)
    above[2:-2, 2:-2, 14:-2] = True
    assert np.abs(u[above]).max() > 0.02 * np.abs(u).max()  # the pressure moves the far side


def test_pressure_transmits_more_than_the_force_only_scheme():
    u_acc, _ = _layer_run("acc")
    u_force, _ = _layer_run("force")
    far = (slice(2, -2), slice(2, -2), slice(15, -2))
    assert np.linalg.norm(u_acc[far]) > 1.2 * np.linalg.norm(u_force[far])
