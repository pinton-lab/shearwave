"""3D collocated cell-centered shear FDTD solver with Kelvin-Voigt viscoelasticity.

Solves: rho * d^2u/dt^2 = mu * laplace(u) + eta * laplace(du/dt) + f_S

where f_S is the solenoidal (divergence-free) projection of the body force.
Uses central-difference time stepping and second-order spatial finite differences
with a Helmholtz-Hodge projection via conjugate-gradient Poisson solver.

Supports both NumPy (CPU) and JAX (GPU/TPU) backends.
"""

# ruff: noqa: ANN001, ANN201, ANN202, FBT002, FBT003, SIM108

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import jit, lax

    _HAS_JAX = True
except Exception:  # pragma: no cover - optional dependency
    jax = None
    jnp = None
    lax = None
    _HAS_JAX = False


def shear_fdtd(  # noqa: PLR0912
    bx,
    by,
    bz,
    rho,
    mu,
    dX,
    dY,
    dZ,
    dT,
    n_steps,
    opts=None,
    callback=None,
):
    """3D collocated cell-centered shear FDTD solver (CPU, numpy).

    Parameters
    ----------
    bx, by, bz : np.ndarray or None
        Body-force components with shape (nx, ny, nz) or (nx, ny, nz, n_steps).
        At least one component must be provided.
    rho, mu : float or np.ndarray
        Density and shear modulus. Scalars or arrays of shape (nx, ny, nz).
    dX, dY, dZ : float
        Grid spacing.
    dT : float
        Time step.
    n_steps : int
        Number of explicit steps.
    opts : dict, optional
        Solver options:
          - vel_damp (0.0)
          - eta (0.0) - Kelvin-Voigt viscosity [Pa*s]
          - env_t (None) - temporal envelope array of length n_steps. When
            provided, body forces are treated as 3D spatial patterns and the
            Helmholtz projection is pre-computed once before the time loop,
            then scaled by env_t[it] each step. This is exact for separable
            forces f(x,t) = b0(x)*g(t) and avoids per-step CG solves.
          - poisson_tol (1e-5)
          - poisson_max_iters (200)
          - reproject_every (0) - if > 0, re-apply the Helmholtz projection to
            the displacement history (u_curr and u_prev) every this many
            steps. The zero-Dirichlet box boundary is not solenoidal-
            preserving, so reflections from the domain edge inject
            divergence at a rate proportional to the wall-normal
            displacement; this option removes it at the cost of two CG
            solves per event. 0 (default) leaves the scheme unchanged.
          - n_threads (None) - number of threads for the time loop and the
            Poisson solve. None reads the environment variable
            SHEARWAVE_NUM_THREADS and otherwise uses 1. A value of -1 uses
            min(8, available CPUs). Grids with fewer than 150,000 cells per
            thread use fewer threads. The result does not depend on the
            number of threads.
          - verbose (False)
          - progress_every (max(1, n_steps//10))
    callback : callable(it, u_center), optional
        Invoked after displacement update each step; receives zero-based index.

    Returns
    -------
    u_center : np.ndarray (nx, ny, nz, 3)
        Displacement at cell centers.
    v_center : np.ndarray (nx, ny, nz, 3)
        Velocity at cell centers.

    """
    # Determine grid shape from any provided body-force component
    ref = bx if bx is not None else (by if by is not None else bz)
    if ref is None:
        msg = "At least one body-force component must be provided."
        raise ValueError(msg)

    opts = opts or {}
    dX, dY, dZ, dT = float(dX), float(dY), float(dZ), float(dT)  # noqa: N806
    vel_damp = float(opts.get("vel_damp", 0.0))
    poisson_tol = opts.get("poisson_tol", 1e-5)
    poisson_max_iters = opts.get("poisson_max_iters", 200)
    n_threads = _resolve_threads(opts.get("n_threads"))
    reproject_every = int(opts.get("reproject_every", 0) or 0)
    if reproject_every < 0:
        msg = "reproject_every must be a non-negative integer."
        raise ValueError(msg)
    verbose = opts.get("verbose", False)
    progress_every = opts.get("progress_every", max(1, n_steps // 10))

    # Shapes and basic fields
    nx, ny, nz = ref.shape[:3]
    env_t = opts.get("env_t")
    if env_t is not None:
        env_t = np.asarray(env_t, dtype=np.float32).ravel()
        if env_t.shape[0] != n_steps:
            msg = f"env_t length ({env_t.shape[0]}) must equal n_steps ({n_steps})."
            raise ValueError(msg)
        # Separable mode: body forces are 3D spatial patterns
        _z3d = np.zeros((nx, ny, nz), dtype=np.float32)
        bx_3d = _z3d if bx is None else np.asarray(bx, dtype=np.float32)
        by_3d = _z3d if by is None else np.asarray(by, dtype=np.float32)
        bz_3d = _z3d if bz is None else np.asarray(bz, dtype=np.float32)
        use_precomputed_projection = True
    else:
        bx = _prepare_body_component(bx, nx, ny, nz, n_steps)
        by = _prepare_body_component(by, nx, ny, nz, n_steps)
        bz = _prepare_body_component(bz, nx, ny, nz, n_steps)
        use_precomputed_projection = False

    rho_field = _prepare_material_field(rho, nx, ny, nz)
    mu_field = _prepare_material_field(mu, nx, ny, nz)
    mu_over_rho = mu_field / rho_field
    inv_rho = 1.0 / rho_field

    eta_field = opts.get("eta", 0.0)
    if np.isscalar(eta_field):
        eta_scalar = float(eta_field)
        if eta_scalar != 0.0:
            eta_field = _prepare_material_field(eta_scalar, nx, ny, nz)
        else:
            eta_field = None
    elif eta_field is None:
        pass
    else:
        eta_field = _prepare_material_field(eta_field, nx, ny, nz)
    if eta_field is not None:
        eta_over_rho = eta_field / rho_field
        has_viscosity = True
    else:
        eta_over_rho = None
        has_viscosity = False

    # Cell-centered displacement history (central difference scheme)
    u_prev = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    u_curr = np.zeros_like(u_prev)
    u_next = np.zeros_like(u_prev)

    mask_center = np.zeros((nx, ny, nz), dtype=np.float32)
    mask_center[1:-1, 1:-1, 1:-1] = 1.0

    dt2 = dT * dT

    initial_u = opts.get("initial_u")
    initial_v = opts.get("initial_v")
    if initial_u is not None:
        initial_u = np.asarray(initial_u, dtype=np.float32)
        if initial_u.shape != u_curr.shape:
            msg = "initial_u must match shape (nx,ny,nz,3)"
            raise ValueError(msg)
        u_curr = initial_u * mask_center[Ellipsis, None]
    if initial_v is not None:
        initial_v = np.asarray(initial_v, dtype=np.float32)
        if initial_v.shape != u_curr.shape:
            msg = "initial_v must match shape (nx,ny,nz,3)"
            raise ValueError(msg)
        u_prev = u_curr - dT * initial_v
        u_prev *= mask_center[Ellipsis, None]

    def project_force(fx, fy, fz):
        fx = fx.astype(np.float32, copy=True)
        fy = fy.astype(np.float32, copy=True)
        fz = fz.astype(np.float32, copy=True)
        return project_vector_field(
            fx,
            fy,
            fz,
            dX,
            dY,
            dZ,
            poisson_tol,
            poisson_max_iters,
            n_threads=n_threads,
        )

    # Pre-compute Helmholtz projection once for separable forces
    if use_precomputed_projection:
        if verbose:
            print("Pre-computing Helmholtz projection (separable force)...")
        fx0, fy0, fz0 = project_force(bx_3d, by_3d, bz_3d)

    # The update is evaluated on the interior only, for the three components
    # at once, in slabs of x-planes small enough for the work arrays to stay in
    # cache.  The arithmetic and its order are those of ``laplacian_center``
    # and of the leapfrog formulas in the comments below, so the result is the
    # same as that of a whole-array, component-by-component evaluation.
    c = (slice(1, -1), slice(1, -1), slice(1, -1))
    dx2, dy2, dz2 = dX**2, dY**2, dZ**2
    one_minus_damp = 1.0 - vel_damp
    slab = _slab_planes(ny * nz * 3 * 4, opts.get("slab_bytes"))

    mu_over_rho_i = mu_over_rho[c][..., None]
    inv_rho_i = inv_rho[c][..., None]
    eta_over_rho_i = eta_over_rho[c][..., None] if has_viscosity else None
    if use_precomputed_projection:
        f0 = np.stack((fx0[c], fy0[c], fz0[c]), axis=-1)

    slab_shape = (slab, ny - 2, nz - 2, 3)
    has_force_arrays = not use_precomputed_projection

    def make_buffers():
        bufs = [np.empty(slab_shape, dtype=np.float32) for _ in range(4)]
        if has_viscosity:
            bufs.append(np.empty((slab + 2, ny, nz, 3), dtype=np.float32))
            bufs.append(np.empty(slab_shape, dtype=np.float32))
        return bufs

    def laplacian_slab(field, lap, work, two_center):
        """7-point Laplacian of the interior planes of ``field`` (m+2, ny, nz, 3).

        ``two_center`` receives ``2 * field`` on those planes.
        """
        np.multiply(field[c], 2.0, out=two_center)
        np.subtract(field[2:, 1:-1, 1:-1], two_center, out=lap)
        np.add(lap, field[:-2, 1:-1, 1:-1], out=lap)
        np.divide(lap, dx2, out=lap)
        np.subtract(field[1:-1, 2:, 1:-1], two_center, out=work)
        np.add(work, field[1:-1, :-2, 1:-1], out=work)
        np.divide(work, dy2, out=work)
        np.add(lap, work, out=lap)
        np.subtract(field[1:-1, 1:-1, 2:], two_center, out=work)
        np.add(work, field[1:-1, 1:-1, :-2], out=work)
        np.divide(work, dz2, out=work)
        np.add(lap, work, out=lap)

    def update_planes(task):
        """Advance the interior planes ``lo .. hi-1`` by one step into ``u_next``."""
        (lo, hi), bufs = task
        for i0 in range(lo, hi, slab):
            i1 = min(i0 + slab, hi)
            m = i1 - i0
            lap, work, two_u, accel = bufs[0][:m], bufs[1][:m], bufs[2][:m], bufs[3][:m]
            u_curr_s = u_curr[i0 - 1 : i1 + 1]
            u_prev_s = u_prev[i0 - 1 : i1 + 1]

            # accel = (mu/rho) * lap(u) + f / rho
            if has_force_arrays:
                accel[..., 0] = step_force[0][i0:i1, 1:-1, 1:-1]
                accel[..., 1] = step_force[1][i0:i1, 1:-1, 1:-1]
                accel[..., 2] = step_force[2][i0:i1, 1:-1, 1:-1]
            else:
                np.multiply(f0[i0 - 1 : i1 - 1], step_force[0], out=accel)
            np.multiply(accel, inv_rho_i[i0 - 1 : i1 - 1], out=accel)
            laplacian_slab(u_curr_s, lap, work, two_u)
            np.multiply(lap, mu_over_rho_i[i0 - 1 : i1 - 1], out=lap)
            np.add(lap, accel, out=accel)

            if has_viscosity:
                # accel += (eta/rho) * lap(v), v = (u_curr - u_prev) / dT
                vel = bufs[4][: m + 2]
                np.subtract(u_curr_s, u_prev_s, out=vel)
                np.divide(vel, dT, out=vel)
                # ``two_u`` is still needed, so ``2 * vel`` goes to a spare array
                laplacian_slab(vel, lap, work, bufs[5][:m])
                np.multiply(lap, eta_over_rho_i[i0 - 1 : i1 - 1], out=lap)
                np.add(accel, lap, out=accel)

            # u_next = 2 u_curr - u_prev + dt^2 accel
            u_next_i = u_next[i0:i1, 1:-1, 1:-1]
            np.multiply(accel, dt2, out=accel)
            np.subtract(two_u, u_prev_s[c], out=u_next_i)
            np.add(u_next_i, accel, out=u_next_i)

            if vel_damp > 0.0:
                # u_next = u_curr + (1 - vel_damp) * (u_next - u_curr)
                u_curr_i = u_curr_s[c]
                np.subtract(u_next_i, u_curr_i, out=u_next_i)
                np.multiply(u_next_i, one_minus_damp, out=u_next_i)
                np.add(u_curr_i, u_next_i, out=u_next_i)

    ranges = _split_range(1, nx - 1, _resolve_threads(n_threads, nx * ny * nz))
    tasks = [(rng, make_buffers()) for rng in ranges]
    pool = ThreadPoolExecutor(len(tasks)) if len(tasks) > 1 else None
    step_force = [None, None, None]

    for it in range(n_steps):
        if use_precomputed_projection:
            step_force[0] = env_t[it]
        else:
            step_force[:] = project_force(bx[..., it], by[..., it], bz[..., it])

        if pool is None:
            update_planes(tasks[0])
        else:
            list(pool.map(update_planes, tasks))

        # zero-Dirichlet box walls
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u_next[:, 0] = 0.0
        u_next[:, -1] = 0.0
        u_next[:, :, 0] = 0.0
        u_next[:, :, -1] = 0.0

        if callback is not None:
            callback(it, u_next)

        if verbose and (it + 1) % progress_every == 0:
            print(f"FDTD it={it + 1}/{n_steps}")

        if callback is None:
            u_prev, u_curr, u_next = u_curr, u_next, u_prev
        else:
            # the callback may keep a reference to the array it was given
            u_prev, u_curr = u_curr, u_next
            u_next = np.empty_like(u_curr)

        if reproject_every and (it + 1) % reproject_every == 0:
            for arr in (u_curr, u_prev):
                px, py, pz = project_force(arr[..., 0], arr[..., 1], arr[..., 2])
                arr[..., 0], arr[..., 1], arr[..., 2] = px, py, pz

    if pool is not None:
        pool.shutdown()

    u_center = u_curr.copy()
    v_center = (u_curr - u_prev) / dT
    return u_center, v_center


def shear_fdtd_jax(  # noqa: PLR0912
    bx,
    by,
    bz,
    rho,
    mu,
    dX,
    dY,
    dZ,
    dT,
    n_steps,
    opts=None,
    callback=None,
    trace_indices=None,
    return_traces=False,
    return_device=False,
    snapshot_stride=None,
):
    """3D collocated cell-centered shear FDTD solver using JAX.

    Returns either NumPy arrays (default) or device arrays if return_device=True.

    When ``opts["env_t"]`` is provided (a 1-D array of length *n_steps*), the
    body forces are treated as 3-D spatial patterns and the Helmholtz projection
    is pre-computed once, then scaled by ``env_t[it]`` each step.

    When ``snapshot_stride`` is provided (a positive int dividing ``n_steps``),
    the solver returns an additional array of shape
    ``(n_steps // snapshot_stride, nx, ny, nz, 3)`` holding ``u_curr`` at the
    end of every ``snapshot_stride`` steps. Snapshots stay on device when
    ``return_device=True`` and are converted to NumPy otherwise. The per-snap
    memory cost is ``nx * ny * nz * 3 * 4`` bytes (~17.7 MB at 145x101x101);
    callers control the time resolution via ``snapshot_stride``. Not supported
    together with ``return_traces=True`` in v1.

    Differentiation
    ---------------
    The solver can be differentiated with ``jax.grad``, ``jax.vjp`` and
    ``jax.jvp`` with respect to the body force (``bx``, ``by``, ``bz``), the
    material fields (``rho``, ``mu``, ``opts["eta"]``), the envelope
    ``opts["env_t"]``, the initial conditions ``opts["initial_u"]`` and
    ``opts["initial_v"]``, and the scalars ``dT`` and ``opts["vel_damp"]``.
    When any of these is a JAX tracer the outputs are returned as JAX arrays
    whatever the value of ``return_device``.

    ``opts["projection"]`` selects the Helmholtz projection of a separable
    force. ``"numpy"`` uses :func:`project_vector_field` (double-precision
    CG, not differentiable), ``"jax"`` uses :func:`project_vector_field_jax`
    (single-precision CG, differentiated as a linear solve) and
    ``"none"`` applies the force as given. The default ``None`` uses
    ``"jax"`` when a force component is a tracer and ``"numpy"`` otherwise,
    so calls without differentiation are unchanged.

    ``opts["checkpoint_every"]`` (a positive int) bounds the memory of
    reverse-mode differentiation. The time loop is divided into segments of
    that many steps, only the state at the start of each segment is stored,
    and each segment is recomputed during the backward pass. With
    ``snapshot_stride`` the segments are the snapshot intervals. Without it
    the backward pass stores two displacement fields per time step.
    """
    _require_jax()
    # Determine grid shape from any provided body-force component
    ref = bx if bx is not None else (by if by is not None else bz)
    if ref is None:
        msg = "At least one body-force component must be provided."
        raise ValueError(msg)
    if callback is not None:
        msg = "callback is not supported in shear_fdtd_jax."
        raise ValueError(msg)
    if return_traces and trace_indices is None:
        msg = "trace_indices must be provided when return_traces=True."
        raise ValueError(msg)
    if snapshot_stride is not None:
        if not isinstance(snapshot_stride, (int, np.integer)) or int(snapshot_stride) <= 0:
            msg = "snapshot_stride must be a positive integer."
            raise ValueError(msg)
        snapshot_stride = int(snapshot_stride)
        if n_steps % snapshot_stride != 0:
            msg = f"n_steps ({n_steps}) must be a multiple of snapshot_stride ({snapshot_stride})."
            raise ValueError(msg)
        if return_traces:
            msg = "return_traces and snapshot_stride are not both supported in v1."
            raise ValueError(msg)

    opts = opts or {}
    if opts.get("reproject_every"):
        msg = "reproject_every is only implemented in the NumPy solver (shear_fdtd)."
        raise NotImplementedError(msg)
    vel_damp = opts.get("vel_damp", 0.0)
    if _is_tracer(vel_damp):
        has_damping = True
    else:
        vel_damp = float(vel_damp)
        has_damping = vel_damp > 0.0
    poisson_tol = float(opts.get("poisson_tol", 1e-5))
    poisson_max_iters = int(opts.get("poisson_max_iters", 200))
    use_jit = bool(opts.get("jit", True))
    projection = opts.get("projection")
    if projection not in {None, "numpy", "jax", "none"}:
        msg = "opts['projection'] must be None, 'numpy', 'jax' or 'none'."
        raise ValueError(msg)
    checkpoint_every = opts.get("checkpoint_every")
    if checkpoint_every is not None:
        checkpoint_every = int(checkpoint_every)
        if checkpoint_every <= 0:
            msg = "checkpoint_every must be a positive integer."
            raise ValueError(msg)

    nx, ny, nz = ref.shape[:3]
    env_t = opts.get("env_t")
    if env_t is not None:
        env_t_jax = jnp.asarray(env_t, dtype=jnp.float32).ravel()
        if env_t_jax.shape[0] != n_steps:
            msg = f"env_t length ({env_t_jax.shape[0]}) must equal n_steps ({n_steps})."
            raise ValueError(msg)
        if projection is None:
            traced_force = any(_is_tracer(b) for b in (bx, by, bz))
            projection = "jax" if traced_force else "numpy"
        if projection == "numpy":
            _z3d = np.zeros((nx, ny, nz), dtype=np.float32)
            bx_3d = _z3d if bx is None else np.asarray(bx, dtype=np.float32)
            by_3d = _z3d if by is None else np.asarray(by, dtype=np.float32)
            bz_3d = _z3d if bz is None else np.asarray(bz, dtype=np.float32)
        else:
            _z3d = jnp.zeros((nx, ny, nz), dtype=jnp.float32)
            bx_3d = _z3d if bx is None else jnp.asarray(bx, dtype=jnp.float32)
            by_3d = _z3d if by is None else jnp.asarray(by, dtype=jnp.float32)
            bz_3d = _z3d if bz is None else jnp.asarray(bz, dtype=jnp.float32)
        use_precomputed_projection = True
    else:
        bx = _prepare_body_component_jax(bx, nx, ny, nz, n_steps)
        by = _prepare_body_component_jax(by, nx, ny, nz, n_steps)
        bz = _prepare_body_component_jax(bz, nx, ny, nz, n_steps)
        use_precomputed_projection = False

    rho_field = _prepare_material_field_jax(rho, nx, ny, nz)
    mu_field = _prepare_material_field_jax(mu, nx, ny, nz)
    mu_over_rho = mu_field / rho_field
    inv_rho = 1.0 / rho_field

    eta_field = opts.get("eta", 0.0)
    if np.isscalar(eta_field) and not _is_tracer(eta_field):
        eta_scalar = float(eta_field)
        if eta_scalar != 0.0:
            eta_field = _prepare_material_field_jax(eta_scalar, nx, ny, nz)
        else:
            eta_field = None
    elif eta_field is None:
        pass
    else:
        eta_field = _prepare_material_field_jax(eta_field, nx, ny, nz)
    if eta_field is not None:
        eta_over_rho = eta_field / rho_field
        has_viscosity = True
    else:
        eta_over_rho = None
        has_viscosity = False

    u_prev = jnp.zeros((nx, ny, nz, 3), dtype=jnp.float32)
    u_curr = jnp.zeros_like(u_prev)
    mask_center = jnp.zeros((nx, ny, nz), dtype=jnp.float32).at[1:-1, 1:-1, 1:-1].set(1.0)
    mask_center_4 = mask_center[..., None]
    dt2 = dT * dT

    initial_u = opts.get("initial_u")
    initial_v = opts.get("initial_v")
    if initial_u is not None:
        initial_u = jnp.asarray(initial_u, dtype=jnp.float32)
        if initial_u.shape != (nx, ny, nz, 3):
            msg = "initial_u must match shape (nx,ny,nz,3)"
            raise ValueError(msg)
        u_curr = initial_u * mask_center_4
    if initial_v is not None:
        initial_v = jnp.asarray(initial_v, dtype=jnp.float32)
        if initial_v.shape != (nx, ny, nz, 3):
            msg = "initial_v must match shape (nx,ny,nz,3)"
            raise ValueError(msg)
        u_prev = (u_curr - dT * initial_v) * mask_center_4

    # Pre-compute or transpose body forces for scan
    if use_precomputed_projection:
        if projection == "numpy":
            fx0_np, fy0_np, fz0_np = project_vector_field(
                bx_3d,
                by_3d,
                bz_3d,
                dX,
                dY,
                dZ,
                poisson_tol,
                poisson_max_iters,
            )
            fx0 = jnp.asarray(fx0_np)
            fy0 = jnp.asarray(fy0_np)
            fz0 = jnp.asarray(fz0_np)
        elif projection == "jax":
            fx0, fy0, fz0 = project_vector_field_jax(
                bx_3d,
                by_3d,
                bz_3d,
                dX,
                dY,
                dZ,
                poisson_tol,
                poisson_max_iters,
            )
        else:
            fx0, fy0, fz0 = bx_3d * mask_center, by_3d * mask_center, bz_3d * mask_center
    else:
        bx_t = jnp.transpose(bx, (3, 0, 1, 2))
        by_t = jnp.transpose(by, (3, 0, 1, 2))
        bz_t = jnp.transpose(bz, (3, 0, 1, 2))
    if trace_indices is not None:
        if not isinstance(trace_indices, (tuple, list)) or len(trace_indices) != 3:
            msg = "trace_indices must be a 3-tuple: (ix, iy, iz)."
            raise ValueError(msg)
        ix_np = np.asarray(trace_indices[0], dtype=np.int32)
        iy_np = np.asarray(trace_indices[1], dtype=np.int32)
        iz_np = np.asarray(trace_indices[2], dtype=np.int32)
        if not (ix_np.shape == iy_np.shape == iz_np.shape):
            msg = "trace index arrays must share the same shape."
            raise ValueError(msg)
        if ix_np.ndim != 1:
            msg = "trace index arrays must be 1D."
            raise ValueError(msg)
        ix = jnp.asarray(ix_np, dtype=jnp.int32)
        iy = jnp.asarray(iy_np, dtype=jnp.int32)
        iz = jnp.asarray(iz_np, dtype=jnp.int32)
    else:
        ix = iy = iz = None

    def _fdtd_core(u_prev_s, u_curr_s, fx, fy, fz):
        lap_u_x = laplacian_center_jax(u_curr_s[..., 0], dX, dY, dZ)
        lap_u_y = laplacian_center_jax(u_curr_s[..., 1], dX, dY, dZ)
        lap_u_z = laplacian_center_jax(u_curr_s[..., 2], dX, dY, dZ)

        accel_x = mu_over_rho * lap_u_x + fx * inv_rho
        accel_y = mu_over_rho * lap_u_y + fy * inv_rho
        accel_z = mu_over_rho * lap_u_z + fz * inv_rho

        if has_viscosity:
            vel_curr = ((u_curr_s - u_prev_s) / dT) * mask_center_4
            lap_v_x = laplacian_center_jax(vel_curr[..., 0], dX, dY, dZ)
            lap_v_y = laplacian_center_jax(vel_curr[..., 1], dX, dY, dZ)
            lap_v_z = laplacian_center_jax(vel_curr[..., 2], dX, dY, dZ)
            accel_x = accel_x + eta_over_rho * lap_v_x
            accel_y = accel_y + eta_over_rho * lap_v_y
            accel_z = accel_z + eta_over_rho * lap_v_z

        u_next = jnp.stack(
            (
                2.0 * u_curr_s[..., 0] - u_prev_s[..., 0] + dt2 * accel_x,
                2.0 * u_curr_s[..., 1] - u_prev_s[..., 1] + dt2 * accel_y,
                2.0 * u_curr_s[..., 2] - u_prev_s[..., 2] + dt2 * accel_z,
            ),
            axis=-1,
        )
        if has_damping:
            u_next = u_curr_s + (1.0 - vel_damp) * (u_next - u_curr_s)
        u_next = u_next * mask_center_4
        if return_traces:
            traces_t = u_next[ix, iy, iz, 2]
        else:
            traces_t = jnp.zeros((0,), dtype=jnp.float32)
        return u_next, traces_t

    def _project_step(fx_in, fy_in, fz_in):
        """Project a time-dependent force at one step."""
        if projection == "none":
            return fx_in * mask_center, fy_in * mask_center, fz_in * mask_center
        return project_vector_field_jax(
            fx_in,
            fy_in,
            fz_in,
            dX,
            dY,
            dZ,
            poisson_tol,
            poisson_max_iters,
        )

    def _force_at(idx):
        """Return (fx, fy, fz) at step ``idx``, projected and ready for _fdtd_core."""
        if use_precomputed_projection:
            scale = env_t_jax[idx]
            return fx0 * scale, fy0 * scale, fz0 * scale
        fx_in = lax.dynamic_index_in_dim(bx_t, idx, axis=0, keepdims=False)
        fy_in = lax.dynamic_index_in_dim(by_t, idx, axis=0, keepdims=False)
        fz_in = lax.dynamic_index_in_dim(bz_t, idx, axis=0, keepdims=False)
        return _project_step(fx_in, fy_in, fz_in)

    if snapshot_stride is not None:
        stride = snapshot_stride
        n_snap = n_steps // stride

        def inner_body(i_inner, carry):
            base, u_prev_s, u_curr_s = carry
            idx = base + i_inner
            fx, fy, fz = _force_at(idx)
            u_next, _ = _fdtd_core(u_prev_s, u_curr_s, fx, fy, fz)
            return (base, u_curr_s, u_next)

        def advance_stride(base, u_prev_s, u_curr_s):
            _, u_prev_new, u_curr_new = lax.fori_loop(
                0,
                stride,
                inner_body,
                (base, u_prev_s, u_curr_s),
            )
            return u_prev_new, u_curr_new

        if checkpoint_every is not None:
            advance_stride = jax.checkpoint(advance_stride)

        def outer_step(carry, base):
            u_prev_s, u_curr_s = carry
            u_prev_new, u_curr_new = advance_stride(base, u_prev_s, u_curr_s)
            return (u_prev_new, u_curr_new), u_curr_new

        def run_snapshot_scan(u_prev0, u_curr0):
            bases = jnp.arange(0, n_snap * stride, stride, dtype=jnp.int32)
            (u_prev_f, u_curr_f), snaps = lax.scan(
                outer_step,
                (u_prev0, u_curr0),
                bases,
            )
            return u_prev_f, u_curr_f, snaps

        if use_jit:
            run_snapshot_scan = jit(run_snapshot_scan)

        u_prev_f, u_curr_f, snapshots = run_snapshot_scan(u_prev, u_curr)
        u_center = u_curr_f
        v_center = (u_curr_f - u_prev_f) / dT
        if return_device or _is_tracer(u_center):
            return u_center, v_center, snapshots
        return np.asarray(u_center), np.asarray(v_center), np.asarray(snapshots)

    if use_precomputed_projection:

        def step(carry, env_val):
            u_prev_s, u_curr_s = carry
            fx, fy, fz = fx0 * env_val, fy0 * env_val, fz0 * env_val
            u_next, traces_t = _fdtd_core(u_prev_s, u_curr_s, fx, fy, fz)
            return (u_curr_s, u_next), traces_t

        scan_inputs = env_t_jax
    else:

        def step(carry, forces_t):
            u_prev_s, u_curr_s = carry
            fx_in, fy_in, fz_in = forces_t
            fx, fy, fz = _project_step(fx_in, fy_in, fz_in)
            u_next, traces_t = _fdtd_core(u_prev_s, u_curr_s, fx, fy, fz)
            return (u_curr_s, u_next), traces_t

        scan_inputs = (bx_t, by_t, bz_t)

    if checkpoint_every is None or checkpoint_every >= n_steps:

        def run_scan(u_prev0, u_curr0):
            (u_prev_f, u_curr_f), traces = lax.scan(step, (u_prev0, u_curr0), scan_inputs)
            return u_prev_f, u_curr_f, traces
    else:
        # Segments of ``checkpoint_every`` steps.  Reverse-mode differentiation
        # stores the state at the start of each segment and recomputes the
        # segment, so the stored history is one segment long.
        n_seg = n_steps // checkpoint_every
        n_main = n_seg * checkpoint_every

        @jax.checkpoint
        def run_segment(carry, inputs_seg):
            return lax.scan(step, carry, inputs_seg)

        def run_scan(u_prev0, u_curr0):
            inputs_main = jax.tree_util.tree_map(
                lambda a: a[:n_main].reshape((n_seg, checkpoint_every, *a.shape[1:])),
                scan_inputs,
            )
            carry, traces = lax.scan(run_segment, (u_prev0, u_curr0), inputs_main)
            traces = traces.reshape((n_main, *traces.shape[2:]))
            if n_main < n_steps:
                inputs_rest = jax.tree_util.tree_map(lambda a: a[n_main:], scan_inputs)
                carry, traces_rest = lax.scan(step, carry, inputs_rest)
                traces = jnp.concatenate((traces, traces_rest), axis=0)
            u_prev_f, u_curr_f = carry
            return u_prev_f, u_curr_f, traces

    if use_jit:
        run_scan = jit(run_scan)

    u_prev_f, u_curr_f, traces = run_scan(u_prev, u_curr)
    u_center = u_curr_f
    v_center = (u_curr_f - u_prev_f) / dT
    if return_device or _is_tracer(u_center):
        if return_traces:
            return u_center, v_center, jnp.transpose(traces, (1, 0))
        return u_center, v_center
    if return_traces:
        return (
            np.asarray(u_center),
            np.asarray(v_center),
            np.asarray(jnp.transpose(traces, (1, 0))),
        )
    return np.asarray(u_center), np.asarray(v_center)


def elastic_solve_static(
    bz,
    dX,
    dY,
    dZ,
    mu,
    tol=1e-6,
    max_iters=1500,
    *,
    verbose=False,
):
    """Solve mu * laplace(u) = -bz with zero Dirichlet boundary via CG.

    CG requires an SPD operator.  ``mu * laplace`` is negative-definite, so we
    solve the equivalent SPD system ``(-mu * laplace) u = bz`` (i.e. we negate
    both the operator and the right-hand side).  The previous formulation used
    ``+mu * laplace`` with rhs ``-bz``, which is negative-definite and caused
    the CG loop to terminate on the first iteration (``denom <= 0``), returning
    an all-zero displacement.
    """
    nx, ny, nz = bz.shape
    mu_field = _prepare_material_field(mu, nx, ny, nz)
    rhs = bz.astype(np.float32)
    u = np.zeros_like(rhs, dtype=np.float32)
    mask = np.zeros_like(rhs, dtype=np.float32)
    mask[1:-1, 1:-1, 1:-1] = 1.0

    def apply_a(x):
        return -mu_field * laplacian_center(x, dX, dY, dZ)

    r = rhs - apply_a(u)
    r *= mask
    p = r.copy()
    rs_old = np.sum(r * r)
    rs0 = max(rs_old, np.finfo(np.float32).eps)

    for it in range(max_iters):
        a_p = apply_a(p)
        denom = np.sum(p * a_p)
        if denom <= 0.0:
            break
        alpha = rs_old / denom
        u = (u + alpha * p) * mask
        r = (r - alpha * a_p) * mask
        rs_new = np.sum(r * r)
        rel = np.sqrt(rs_new / rs0)
        if verbose and (it == 0 or (it + 1) % 25 == 0 or rel < tol):
            print(
                f"CG (CPU): it={it + 1}/{max_iters}, |r|={np.sqrt(rs_new):.3e}, rel={rel:.3e}",
            )
        if rel < tol:
            break
        beta = rs_new / max(rs_old, np.finfo(np.float32).eps)
        p = (r + beta * p) * mask
        rs_old = rs_new

    return u


def project_body_force_to_shear(
    bz,
    dX,
    dY,
    dZ,
    tol=5e-5,
    max_iters=400,
):
    """Project body force (initially only z component) to be divergence-free."""
    bz = bz.astype(np.float32)
    nx, ny, nz = bz.shape
    fx = np.zeros_like(bz)
    fy = np.zeros_like(bz)
    return project_vector_field(fx, fy, bz.copy(), dX, dY, dZ, tol, max_iters)


def project_vector_field(
    fx,
    fy,
    fz,
    dX,
    dY,
    dZ,
    tol,
    max_iters,
    n_threads=None,
):
    """Project a vector field to be divergence-free (Helmholtz decomposition).

    The field is restricted to the interior (zeroed on the one-voxel boundary
    layer) *before* its divergence is taken, so that the divergence the
    Poisson solve removes is the divergence of the field that is actually
    returned.  Taking the divergence first and masking afterwards leaves a
    residual ``f_boundary / (2h)`` in the layer adjacent to the domain edge
    whenever the input is non-zero on the boundary layer.
    """
    nx, ny, nz = fx.shape
    mask_center = np.zeros((nx, ny, nz), dtype=np.float32)
    mask_center[1:-1, 1:-1, 1:-1] = 1.0
    fx = fx.astype(np.float32, copy=False) * mask_center
    fy = fy.astype(np.float32, copy=False) * mask_center
    fz = fz.astype(np.float32, copy=False) * mask_center

    div_f = divergence_center(fx, fy, fz, dX, dY, dZ)
    div_f *= mask_center
    if np.max(np.abs(div_f)) < 1e-12:
        fx *= mask_center
        fy *= mask_center
        fz *= mask_center
        return fx, fy, fz

    phi = poisson_cg(
        -div_f, dX, dY, dZ, mask_center, tol=tol, max_iters=max_iters, n_threads=n_threads
    )
    gx, gy, gz = gradient_center(phi, dX, dY, dZ)
    fx = (fx - gx) * mask_center
    fy = (fy - gy) * mask_center
    fz = (fz - gz) * mask_center
    return fx, fy, fz


def laplacian_center(field, dX, dY, dZ):
    """Compute Laplacian at cell centers using second-order finite differences."""
    dtype = field.dtype
    lap = np.zeros_like(field, dtype=dtype)
    lap[1:-1, 1:-1, 1:-1] = (
        (field[2:, 1:-1, 1:-1] - 2.0 * field[1:-1, 1:-1, 1:-1] + field[:-2, 1:-1, 1:-1]) / (dX**2)
        + (field[1:-1, 2:, 1:-1] - 2.0 * field[1:-1, 1:-1, 1:-1] + field[1:-1, :-2, 1:-1]) / (dY**2)
        + (field[1:-1, 1:-1, 2:] - 2.0 * field[1:-1, 1:-1, 1:-1] + field[1:-1, 1:-1, :-2]) / (dZ**2)
    )
    return lap


def divergence_faces_to_center(vx, vy, vz, dX, dY, dZ):
    """Compute divergence from face-centered velocities to cell centers."""
    dtype = np.result_type(vx.dtype, vy.dtype, vz.dtype)
    div = np.zeros((vx.shape[0] - 1, vy.shape[1] - 1, vz.shape[2] - 1), dtype=dtype)
    div += (vx[1:, :, :] - vx[:-1, :, :]) / dX
    div += (vy[:, 1:, :] - vy[:, :-1, :]) / dY
    div += (vz[:, :, 1:] - vz[:, :, :-1]) / dZ
    return div


def divergence_center(fx, fy, fz, dX, dY, dZ):
    """Compute divergence at cell centers using central differences."""
    dtype = np.result_type(fx.dtype, fy.dtype, fz.dtype)
    div = np.zeros_like(fx, dtype=dtype)
    div[1:-1, 1:-1, 1:-1] = (
        (fx[2:, 1:-1, 1:-1] - fx[:-2, 1:-1, 1:-1]) / (2.0 * dX)
        + (fy[1:-1, 2:, 1:-1] - fy[1:-1, :-2, 1:-1]) / (2.0 * dY)
        + (fz[1:-1, 1:-1, 2:] - fz[1:-1, 1:-1, :-2]) / (2.0 * dZ)
    )
    return div


def gradient_center(phi, dX, dY, dZ):
    """Compute gradient at cell centers using central differences."""
    dtype = phi.dtype
    gx = np.zeros_like(phi, dtype=dtype)
    gy = np.zeros_like(phi, dtype=dtype)
    gz = np.zeros_like(phi, dtype=dtype)
    gx[1:-1, 1:-1, 1:-1] = (phi[2:, 1:-1, 1:-1] - phi[:-2, 1:-1, 1:-1]) / (2.0 * dX)
    gy[1:-1, 1:-1, 1:-1] = (phi[1:-1, 2:, 1:-1] - phi[1:-1, :-2, 1:-1]) / (2.0 * dY)
    gz[1:-1, 1:-1, 1:-1] = (phi[1:-1, 1:-1, 2:] - phi[1:-1, 1:-1, :-2]) / (2.0 * dZ)
    return gx, gy, gz


# --- JAX variants ---


def _require_jax():
    if not _HAS_JAX:
        msg = "JAX is required for *_jax functions. Install with `pip install jax`."
        raise ImportError(msg)


def _is_tracer(x):
    """Return True when ``x`` is a JAX tracer (a value under transformation)."""
    return _HAS_JAX and isinstance(x, jax.core.Tracer)


def _prepare_body_component_jax(comp, nx, ny, nz, n_steps):
    _require_jax()
    if comp is None:
        return jnp.zeros((nx, ny, nz, n_steps), dtype=jnp.float32)
    if _is_tracer(comp):
        comp = jnp.asarray(comp, dtype=jnp.float32)
        if comp.ndim == 3:
            comp = jnp.repeat(comp[..., None], n_steps, axis=3)
    else:
        comp = np.asarray(comp, dtype=np.float32)
        if comp.ndim == 3:
            comp = np.repeat(comp[..., np.newaxis], n_steps, axis=3)
    if comp.ndim != 4 or comp.shape != (nx, ny, nz, n_steps):
        msg = "Body-force component has incompatible shape."
        raise ValueError(msg)
    return jnp.asarray(comp)


def _prepare_material_field_jax(field, nx, ny, nz):
    _require_jax()
    if _is_tracer(field):
        field = jnp.asarray(field, dtype=jnp.float32)
        if field.ndim == 0:
            return jnp.broadcast_to(field, (nx, ny, nz))
    elif np.isscalar(field):
        return jnp.full((nx, ny, nz), float(field), dtype=jnp.float32)
    else:
        field = jnp.asarray(np.asarray(field, dtype=np.float32))
    if field.shape != (nx, ny, nz):
        msg = "Material field has incompatible shape."
        raise ValueError(msg)
    return field


def laplacian_center_jax(field, dX, dY, dZ):
    """Compute Laplacian at cell centers (JAX)."""
    _require_jax()
    field = jnp.asarray(field)
    lap_inner = (
        (field[2:, 1:-1, 1:-1] - 2.0 * field[1:-1, 1:-1, 1:-1] + field[:-2, 1:-1, 1:-1]) / (dX**2)
        + (field[1:-1, 2:, 1:-1] - 2.0 * field[1:-1, 1:-1, 1:-1] + field[1:-1, :-2, 1:-1]) / (dY**2)
        + (field[1:-1, 1:-1, 2:] - 2.0 * field[1:-1, 1:-1, 1:-1] + field[1:-1, 1:-1, :-2]) / (dZ**2)
    )
    return jnp.zeros_like(field).at[1:-1, 1:-1, 1:-1].set(lap_inner)


def divergence_center_jax(fx, fy, fz, dX, dY, dZ):
    """Compute divergence at cell centers (JAX)."""
    _require_jax()
    fx = jnp.asarray(fx)
    fy = jnp.asarray(fy)
    fz = jnp.asarray(fz)
    div_inner = (
        (fx[2:, 1:-1, 1:-1] - fx[:-2, 1:-1, 1:-1]) / (2.0 * dX)
        + (fy[1:-1, 2:, 1:-1] - fy[1:-1, :-2, 1:-1]) / (2.0 * dY)
        + (fz[1:-1, 1:-1, 2:] - fz[1:-1, 1:-1, :-2]) / (2.0 * dZ)
    )
    return jnp.zeros_like(fx).at[1:-1, 1:-1, 1:-1].set(div_inner)


def gradient_center_jax(phi, dX, dY, dZ):
    """Compute gradient at cell centers (JAX)."""
    _require_jax()
    phi = jnp.asarray(phi)
    gx = jnp.zeros_like(phi)
    gy = jnp.zeros_like(phi)
    gz = jnp.zeros_like(phi)
    gx = gx.at[1:-1, 1:-1, 1:-1].set(
        (phi[2:, 1:-1, 1:-1] - phi[:-2, 1:-1, 1:-1]) / (2.0 * dX),
    )
    gy = gy.at[1:-1, 1:-1, 1:-1].set(
        (phi[1:-1, 2:, 1:-1] - phi[1:-1, :-2, 1:-1]) / (2.0 * dY),
    )
    gz = gz.at[1:-1, 1:-1, 1:-1].set(
        (phi[1:-1, 1:-1, 2:] - phi[1:-1, 1:-1, :-2]) / (2.0 * dZ),
    )
    return gx, gy, gz


def poisson_cg_jax(rhs, dX, dY, dZ, mask_center, tol=1e-4, max_iters=200):
    """Solve ``div(grad(phi)) = -rhs`` via CG (JAX; see :func:`poisson_cg`).

    The solve is registered with ``lax.custom_linear_solve``.  Its derivative
    is therefore the same linear solve applied to the tangent or cotangent,
    and no CG iterate is stored for reverse-mode differentiation.  The
    derivative is that of the exact solve, so it differs from the derivative
    of the truncated iteration by the CG truncation error.
    """
    _require_jax()
    rhs = jnp.asarray(rhs)
    dtype = rhs.dtype
    mask = jnp.asarray(mask_center, dtype=dtype)
    eps = jnp.finfo(dtype).eps
    max_iters = int(max_iters)

    def apply_a(x):
        gx, gy, gz = gradient_center_jax(x, dX, dY, dZ)
        return -divergence_center_jax(gx, gy, gz, dX, dY, dZ)

    def matvec(x):
        return apply_a(x * mask) * mask

    def cg_solve(_matvec, b):
        # The operator acts on the interior only.  The right-hand side of the
        # transposed solve in reverse mode is not zero on the outer layer, so
        # it is restricted here.
        r0 = b * mask
        rs_old0 = jnp.sum(r0 * r0)
        rs0 = jnp.maximum(rs_old0, eps)

        def cond_fun(state):
            _phi, _r, _p, _rs_old, active, k = state
            return active & (k < max_iters)

        def body_fun(state):
            phi, r, p, rs_old, _active, k = state
            a_p = apply_a(p) * mask
            denom = jnp.sum(p * a_p)
            valid_denom = jnp.isfinite(denom) & (denom > 0.0)
            safe_denom = jnp.where(valid_denom, denom, jnp.array(1.0, dtype=dtype))

            alpha = rs_old / safe_denom
            phi_new = (phi + alpha * p) * mask
            r_new = (r - alpha * a_p) * mask
            rs_new = jnp.sum(r_new * r_new)
            finite_rs = jnp.isfinite(rs_new)
            rel = jnp.sqrt(rs_new / rs0)
            can_update = valid_denom & finite_rs
            keep_iterating = can_update & (rel >= tol)

            beta = rs_new / jnp.maximum(rs_old, eps)
            p_new = (r_new + beta * p) * mask

            phi_out = jnp.where(can_update, phi_new, phi)
            r_out = jnp.where(can_update, r_new, r)
            p_out = jnp.where(can_update, p_new, p)
            rs_old_out = jnp.where(can_update, rs_new, rs_old)
            return phi_out, r_out, p_out, rs_old_out, keep_iterating, k + 1

        state0 = (jnp.zeros_like(b), r0, r0, rs_old0, jnp.array(True), jnp.array(0, jnp.int32))
        phi, _, _, _, _, _ = lax.while_loop(cond_fun, body_fun, state0)
        return phi

    phi = lax.custom_linear_solve(matvec, rhs * mask, cg_solve, symmetric=True)
    return phi.astype(dtype)


def project_vector_field_jax(
    fx,
    fy,
    fz,
    dX,
    dY,
    dZ,
    tol,
    max_iters,
):
    """Project a vector field to be divergence-free (JAX).

    See :func:`project_vector_field`: the input is restricted to the interior
    before its divergence is taken.
    """
    _require_jax()
    nx, ny, nz = fx.shape
    mask_center = jnp.zeros((nx, ny, nz), dtype=jnp.float32).at[1:-1, 1:-1, 1:-1].set(1.0)
    fx = jnp.asarray(fx, dtype=jnp.float32) * mask_center
    fy = jnp.asarray(fy, dtype=jnp.float32) * mask_center
    fz = jnp.asarray(fz, dtype=jnp.float32) * mask_center

    div_f = divergence_center_jax(fx, fy, fz, dX, dY, dZ) * mask_center

    # A zero divergence makes the CG solve return zero without iterating, so
    # no separate branch is needed for a solenoidal or zero field.  The whole
    # projection is linear in the field, which keeps its derivative defined
    # when the field is zero.
    phi = poisson_cg_jax(-div_f, dX, dY, dZ, mask_center, tol=tol, max_iters=max_iters)
    gx, gy, gz = gradient_center_jax(phi, dX, dY, dZ)
    return (fx - gx) * mask_center, (fy - gy) * mask_center, (fz - gz) * mask_center


def project_body_force_to_shear_jax(
    bz,
    dX,
    dY,
    dZ,
    tol=5e-5,
    max_iters=400,
):
    """Project body force to be divergence-free (JAX)."""
    _require_jax()
    bz = jnp.asarray(bz, dtype=jnp.float32)
    fx = jnp.zeros_like(bz)
    fy = jnp.zeros_like(bz)
    return project_vector_field_jax(fx, fy, bz, dX, dY, dZ, tol, max_iters)


def average_to_face_x(center):
    """Average cell-center values to x-faces."""
    nx, ny, nz = center.shape
    face = np.zeros((nx + 1, ny, nz), dtype=center.dtype)
    face[1:nx, :, :] = 0.5 * (center[1:, :, :] + center[:-1, :, :])
    return face


def average_to_face_y(center):
    """Average cell-center values to y-faces."""
    nx, ny, nz = center.shape
    face = np.zeros((nx, ny + 1, nz), dtype=center.dtype)
    face[:, 1:ny, :] = 0.5 * (center[:, 1:, :] + center[:, :-1, :])
    return face


def average_to_face_z(center):
    """Average cell-center values to z-faces."""
    nx, ny, nz = center.shape
    face = np.zeros((nx, ny, nz + 1), dtype=center.dtype)
    face[:, :, 1:nz] = 0.5 * (center[:, :, 1:] + center[:, :, :-1])
    return face


def face_mu_over_rho(mu_over_rho, axis):
    """Average mu/rho from cell centers to faces along given axis."""
    nx, ny, nz = mu_over_rho.shape
    if axis == "x":
        acc = np.zeros((nx + 1, ny, nz), dtype=mu_over_rho.dtype)
        acc[1:nx, :, :] = 0.5 * (mu_over_rho[1:, :, :] + mu_over_rho[:-1, :, :])
    elif axis == "y":
        acc = np.zeros((nx, ny + 1, nz), dtype=mu_over_rho.dtype)
        acc[:, 1:ny, :] = 0.5 * (mu_over_rho[:, 1:, :] + mu_over_rho[:, :-1, :])
    elif axis == "z":
        acc = np.zeros((nx, ny, nz + 1), dtype=mu_over_rho.dtype)
        acc[:, :, 1:nz] = 0.5 * (mu_over_rho[:, :, 1:] + mu_over_rho[:, :, :-1])
    else:
        msg = "axis must be 'x', 'y', or 'z'"
        raise ValueError(msg)
    return acc


def project_face_forces(
    bx_face,
    by_face,
    bz_face,
    dX,
    dY,
    dZ,
    mask_x,
    mask_y,
    mask_z,
    mask_center,
    tol,
    max_iters,
):
    """Project face-centered forces to be divergence-free.

    NOTE: currently unused (no call site).  It also predates the fix to
    :func:`poisson_cg`, which now inverts the collocated ``div_center(grad_center)``
    operator rather than the face-based Laplacian implied by these staggered
    differences.  If this staggered projection path is revived, ``poisson_cg``
    must be given a face-consistent operator (and the RHS sign checked); as
    written the two operators are mismatched.
    """
    div_q = (
        (bx_face[1:, :, :] - bx_face[:-1, :, :]) / dX
        + (by_face[:, 1:, :] - by_face[:, :-1, :]) / dY
        + (bz_face[:, :, 1:] - bz_face[:, :, :-1]) / dZ
    )
    div_q *= mask_center

    if np.max(np.abs(div_q)) < 1e-12:
        return bx_face * mask_x, by_face * mask_y, bz_face * mask_z

    phi = poisson_cg(div_q, dX, dY, dZ, mask_center, tol=tol, max_iters=max_iters)
    grad_phi_x = (phi[1:, :, :] - phi[:-1, :, :]) / dX
    grad_phi_y = (phi[:, 1:, :] - phi[:, :-1, :]) / dY
    grad_phi_z = (phi[:, :, 1:] - phi[:, :, :-1]) / dZ

    bx_face[1:-1, :, :] -= grad_phi_x
    by_face[:, 1:-1, :] -= grad_phi_y
    bz_face[:, :, 1:-1] -= grad_phi_z

    bx_face *= mask_x
    by_face *= mask_y
    bz_face *= mask_z
    return bx_face, by_face, bz_face


def poisson_cg(
    rhs, dX, dY, dZ, mask_center, tol=1e-4, max_iters=200, slab_bytes=None, n_threads=None
):
    """Solve the discrete Poisson equation ``div(grad(phi)) = -rhs`` via CG.

    The operator is the composition ``div_center(grad_center(.))`` (not the
    compact 7-point ``laplacian_center``).  Using the same first-difference
    div/grad operators that the Helmholtz projection applies is what makes
    ``f - grad(phi)`` discretely divergence-free; inverting the compact
    Laplacian instead leaves a residual divergence.  Callers pass ``-div_f`` so
    that ``phi`` satisfies ``div(grad(phi)) = div_f``.
    """
    rhs64 = rhs.astype(np.float64, copy=False)
    mask64 = mask_center.astype(np.float64, copy=False)
    phi = np.zeros_like(rhs64)

    # ``-div(grad(x))`` is evaluated on the interior in slabs of x-planes small
    # enough for the work arrays to stay in cache, in the arithmetic order of
    # ``gradient_center`` and ``divergence_center``.
    nx, ny, nz = rhs64.shape
    c = (slice(1, -1), slice(1, -1), slice(1, -1))
    two_dx, two_dy, two_dz = 2.0 * dX, 2.0 * dY, 2.0 * dZ
    slab = _slab_planes(ny * nz * 8, slab_bytes)
    a_p = np.zeros_like(rhs64)
    work = np.empty_like(rhs64)

    def make_buffers():
        # gradient components on a slab; the outer layer of each stays zero
        return (
            np.zeros((slab + 2, ny - 2, nz - 2)),
            np.zeros((slab, ny, nz - 2)),
            np.zeros((slab, ny - 2, nz)),
            np.empty((slab, ny - 2, nz - 2)),
            np.empty((slab, ny - 2, nz - 2)),
        )

    # With the standard interior mask, multiplying by the mask changes nothing
    # because every array is already zero on the outer layer.
    interior_mask = np.zeros_like(mask64)
    interior_mask[c] = 1.0
    apply_mask = not np.array_equal(mask64, interior_mask)
    del interior_mask

    n_threads = _resolve_threads(n_threads, nx * ny * nz)
    interior_tasks = [(rng, make_buffers()) for rng in _split_range(1, nx - 1, n_threads)]
    full_ranges = _split_range(0, nx, n_threads)
    pool = ThreadPoolExecutor(n_threads) if n_threads > 1 else None

    def run(fn, items):
        if pool is None or len(items) == 1:
            for item in items:
                fn(item)
        else:
            list(pool.map(fn, items))

    def apply_a_planes(task):
        """Write ``-div(grad(p))`` on the interior planes ``lo .. hi-1`` into ``a_p``."""
        (lo_t, hi_t), (gx_buf, gy_buf, gz_buf, div_buf, work_buf) = task
        x = p
        for i0 in range(lo_t, hi_t, slab):
            i1 = min(i0 + slab, hi_t)
            m = i1 - i0
            # d/dx on planes i0-1 .. i1; it is zero on the two outer planes
            gx = gx_buf[: m + 2]
            lo, hi = max(i0 - 1, 1), min(i1 + 1, nx - 1)
            if lo > i0 - 1:
                gx[0] = 0.0
            if hi < i1 + 1:
                gx[m + 1] = 0.0
            gx_i = gx[lo - i0 + 1 : hi - i0 + 1]
            np.subtract(x[lo + 1 : hi + 1, 1:-1, 1:-1], x[lo - 1 : hi - 1, 1:-1, 1:-1], out=gx_i)
            np.divide(gx_i, two_dx, out=gx_i)
            gy, gz, div, wk = gy_buf[:m], gz_buf[:m], div_buf[:m], work_buf[:m]
            gy_i = gy[:, 1:-1]
            np.subtract(x[i0:i1, 2:, 1:-1], x[i0:i1, :-2, 1:-1], out=gy_i)
            np.divide(gy_i, two_dy, out=gy_i)
            gz_i = gz[:, :, 1:-1]
            np.subtract(x[i0:i1, 1:-1, 2:], x[i0:i1, 1:-1, :-2], out=gz_i)
            np.divide(gz_i, two_dz, out=gz_i)

            np.subtract(gx[2:], gx[:-2], out=div)
            np.divide(div, two_dx, out=div)
            np.subtract(gy[:, 2:], gy[:, :-2], out=wk)
            np.divide(wk, two_dy, out=wk)
            np.add(div, wk, out=div)
            np.subtract(gz[:, :, 2:], gz[:, :, :-2], out=wk)
            np.divide(wk, two_dz, out=wk)
            np.add(div, wk, out=div)
            np.negative(div, out=a_p[i0:i1, 1:-1, 1:-1])

    def p_dot_a_p(rng):
        """Mask ``a_p`` and write ``p * a_p`` into ``work``."""
        sl = slice(*rng)
        if apply_mask:
            np.multiply(a_p[sl], mask64[sl], out=a_p[sl])
        np.multiply(p[sl], a_p[sl], out=work[sl])

    def update_phi_r(rng):
        """Update ``phi += alpha p`` and ``r -= alpha A p``, and write ``r * r`` into ``work``."""
        sl = slice(*rng)
        np.multiply(p[sl], alpha, out=work[sl])
        np.add(phi[sl], work[sl], out=phi[sl])
        np.multiply(a_p[sl], alpha, out=work[sl])
        np.subtract(r[sl], work[sl], out=r[sl])
        if apply_mask:
            np.multiply(phi[sl], mask64[sl], out=phi[sl])
            np.multiply(r[sl], mask64[sl], out=r[sl])
        np.multiply(r[sl], r[sl], out=work[sl])

    def update_p(rng):
        """Set ``p = r + beta p``."""
        sl = slice(*rng)
        np.multiply(p[sl], beta, out=p[sl])
        np.add(r[sl], p[sl], out=p[sl])
        if apply_mask:
            np.multiply(p[sl], mask64[sl], out=p[sl])

    # phi = 0, so the initial residual is the masked right-hand side.  The
    # inner products are summed over the whole array in one call, so their
    # value does not depend on how the planes are divided among threads.
    r = rhs64 * mask64
    p = r.copy()
    rs_old = np.sum(np.multiply(r, r, out=work))
    rs0 = max(rs_old, np.finfo(np.float64).eps)

    for _ in range(max_iters):
        run(apply_a_planes, interior_tasks)
        run(p_dot_a_p, full_ranges)
        denom = np.sum(work)
        if not np.isfinite(denom) or denom <= 0.0:
            break
        alpha = rs_old / denom
        run(update_phi_r, full_ranges)
        rs_new = np.sum(work)
        if not np.isfinite(rs_new):
            break
        if np.sqrt(rs_new / rs0) < tol:
            break
        beta = rs_new / max(rs_old, np.finfo(np.float64).eps)
        run(update_p, full_ranges)
        rs_old = rs_new

    if pool is not None:
        pool.shutdown()

    return phi.astype(rhs.dtype, copy=False)


_SLAB_BYTES = 1024 * 1024
_MIN_CELLS_PER_THREAD = 150_000


def _slab_planes(plane_bytes, slab_bytes=None):
    """Return the number of x-planes per slab for cache-blocked evaluation.

    ``plane_bytes`` is the size of one x-plane of the field.  ``slab_bytes``
    is the target size of one work array (default 1 MB).
    """
    target = _SLAB_BYTES if slab_bytes is None else slab_bytes
    return max(1, int(target // max(1, plane_bytes)))


def _resolve_threads(n_threads=None, n_cells=None):
    """Return the number of worker threads.

    ``None`` reads the environment variable ``SHEARWAVE_NUM_THREADS`` and
    otherwise uses 1, so that callers running several solver processes do not
    oversubscribe the CPU.  ``-1`` uses ``min(8, available CPUs)``.  When ``n_cells`` is given the
    count is reduced so that each thread has at least 150,000 grid cells,
    because threads slow down small grids.
    """
    if n_threads is None:
        env = os.environ.get("SHEARWAVE_NUM_THREADS")
        n_threads = int(env) if env else 1
    if int(n_threads) < 0:
        try:
            available = len(os.sched_getaffinity(0))
        except AttributeError:
            available = os.cpu_count() or 1
        n_threads = min(8, available)
    n_threads = max(1, int(n_threads))
    if n_cells is not None:
        n_threads = min(n_threads, max(1, int(n_cells) // _MIN_CELLS_PER_THREAD))
    return n_threads


def _split_range(start, stop, n_parts):
    """Split ``start .. stop-1`` into at most ``n_parts`` contiguous ranges."""
    n = max(0, stop - start)
    n_parts = max(1, min(n_parts, n))
    edges = [start + (n * k) // n_parts for k in range(n_parts + 1)]
    return [(edges[k], edges[k + 1]) for k in range(n_parts)]


def hann1d(n):
    """Return a 1D Hann window of length n."""
    if n <= 1:
        return np.ones((n,), dtype=np.float32)
    return np.hanning(n).astype(np.float32)


def _prepare_body_component(comp, nx, ny, nz, n_steps):
    if comp is None:
        return np.zeros((nx, ny, nz, n_steps), dtype=np.float32)
    comp = np.asarray(comp, dtype=np.float32)
    if comp.ndim == 3:
        comp = np.repeat(comp[..., np.newaxis], n_steps, axis=3)
    if comp.ndim != 4 or comp.shape != (nx, ny, nz, n_steps):
        msg = "Body-force component has incompatible shape."
        raise ValueError(msg)
    return comp


def _prepare_material_field(field, nx, ny, nz):
    if np.isscalar(field):
        return np.full((nx, ny, nz), float(field), dtype=np.float32)
    field = np.asarray(field, dtype=np.float32)
    if field.shape != (nx, ny, nz):
        msg = "Material field has incompatible shape."
        raise ValueError(msg)
    return field
