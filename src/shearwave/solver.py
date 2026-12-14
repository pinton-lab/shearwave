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
          - absorbing (None) - opt-in absorbing layer on the box faces, see
            :func:`absorbing_layer`. None (default) leaves the scheme
            unchanged.
          - mu_form ("local") - form of the elastic and viscous terms for
            non-uniform mu and eta. "local" (default) is mu * laplace(u),
            the scheme as before. "conservative" is div(mu grad u) and
            "symmetric" is div(mu (grad u + grad u^T)), both with mu and
            eta averaged to the cell faces, see :func:`stress_divergence`.
            For uniform mu "conservative" equals "local" up to rounding,
            and so does "symmetric" when the displacement is discretely
            divergence-free. "symmetric" without a projection of the
            acceleration is an elastic solid with zero Poisson ratio, so
            it also carries a compressional wave at sqrt(2) times the
            shear speed. Its stability limit equals that of "local" for
            uniform mu. For non-uniform mu a time step smaller by a factor
            sqrt(2) is always sufficient.
          - face_average ("harmonic") - "harmonic" or "arithmetic" average
            of mu and eta at the cell faces, for the two forms above.
          - domain (None) - boolean array (nx, ny, nz), True inside the
            region Omega where the medium moves. The displacement is zero
            outside. With a domain, mu_form defaults to "conservative"
            ("local" is not available) and the force is projected on the
            domain (force_projection).
          - domain_bc ("clamped") - condition on the surface of the domain.
            "clamped": no slip, the displacement is zero in the cells
            outside. "slip": free slip, no stress crosses the faces between
            the domain and the outside, and the component of the
            displacement along the surface normal is removed in the
            boundary cells after each step. The normal is the gradient of
            the mask smoothed with a Gaussian of one cell.
          - slip_normal_removal (True) - False skips the removal of the
            normal component at a slip wall. With incompressible "acc"
            the projection already removes the flux through the surface,
            and the removal step adds divergence in the boundary cells.
          - force_projection - "box": the force is made divergence-free on
            the whole box (default without a domain, the scheme as
            before). "domain": on the domain, with no flux through its
            surface, see :class:`DomainProjector` (default with a domain).
          - incompressible ("force") - "force": only the force is
            projected. "acc": the acceleration of each step is projected
            with :class:`DomainProjector`, so the displacement stays
            discretely divergence-free. One Poisson solve per step.
          - projection_tol (1e-8), projection_max_iters (4000),
            projection_precondition (True) - conjugate gradients of
            :class:`DomainProjector`.
          - projection_stats (None) - a dict that receives the number of
            calls, the iterations and the largest final residual.
          - precision ("single") - "single" or "double": the precision of
            the displacement, of the material fields and of the time
            stepping. The returned arrays have that precision.
          - projection_precision - "single" or "double": the precision of
            the divergence and of the gradient in the box projection of
            the force. Defaults to the value of precision. The Poisson
            solve and :class:`DomainProjector` are in double precision in
            all cases.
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
    ftype, ptype = _precision_options(opts)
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
        env_t = np.asarray(env_t, dtype=ftype).ravel()
        if env_t.shape[0] != n_steps:
            msg = f"env_t length ({env_t.shape[0]}) must equal n_steps ({n_steps})."
            raise ValueError(msg)
        # Separable mode: body forces are 3D spatial patterns
        _z3d = np.zeros((nx, ny, nz), dtype=ftype)
        bx_3d = _z3d if bx is None else np.asarray(bx, dtype=ftype)
        by_3d = _z3d if by is None else np.asarray(by, dtype=ftype)
        bz_3d = _z3d if bz is None else np.asarray(bz, dtype=ftype)
        use_precomputed_projection = True
    else:
        bx = _prepare_body_component(bx, nx, ny, nz, n_steps, ftype)
        by = _prepare_body_component(by, nx, ny, nz, n_steps, ftype)
        bz = _prepare_body_component(bz, nx, ny, nz, n_steps, ftype)
        use_precomputed_projection = False

    rho_field = _prepare_material_field(rho, nx, ny, nz, ftype)
    mu_field = _prepare_material_field(mu, nx, ny, nz, ftype)
    mu_over_rho = mu_field / rho_field
    inv_rho = 1.0 / rho_field

    absorbing = _absorbing_spec(opts.get("absorbing"), (nx, ny, nz))
    if absorbing is not None:
        c_ref = absorbing["c_ref"]
        if c_ref is None and absorbing["sigma_max"] is None:
            c_ref = float(np.sqrt(np.mean(mu_over_rho, dtype=np.float64)))
        layout = _absorbing_layout(absorbing, (dX, dY, dZ))
        sig_x, sig_y, sig_z = _absorbing_sigma(absorbing, layout, c_ref)
        # per-step factors applied to (u_next - u_curr); vel_damp is folded in
        keep_x = (np.exp(-sig_x * dT) * (1.0 - vel_damp)).astype(ftype)
        keep_yz = np.exp(-(sig_y[:, None] + sig_z[None, :]) * dT).astype(ftype)
        # The y-z factors are stored per plane with the component axis
        # expanded, so that NumPy's inner loop runs over a whole plane.
        plane = (ny - 2, nz - 2, 3)
        keep_x_i = keep_x[1:-1, None, None, None]
        keep_yz_i = np.ascontiguousarray(np.broadcast_to(keep_yz[1:-1, 1:-1, None], plane))
    stretched = absorbing is not None and absorbing["stretch"] > 1.0
    if stretched:
        if reproject_every:
            msg = "reproject_every is not supported with a stretched absorbing layer (stretch > 1)."
            raise ValueError(msg)
        (cxp, cxm), (cyp, cym), (czp, czm) = _stretched_laplacian_coefficients(layout[1], ftype)
        cxp, cxm = cxp[:, None, None, None], cxm[:, None, None, None]
        cyp, cym = (
            np.ascontiguousarray(np.broadcast_to(a[:, None, None], plane)) for a in (cyp, cym)
        )
        czp, czm = (
            np.ascontiguousarray(np.broadcast_to(a[None, :, None], plane)) for a in (czp, czm)
        )

    eta_field = opts.get("eta", 0.0)
    if np.isscalar(eta_field):
        eta_scalar = float(eta_field)
        if eta_scalar != 0.0:
            eta_field = _prepare_material_field(eta_scalar, nx, ny, nz, ftype)
        else:
            eta_field = None
    elif eta_field is None:
        pass
    else:
        eta_field = _prepare_material_field(eta_field, nx, ny, nz, ftype)
    if eta_field is not None:
        eta_over_rho = eta_field / rho_field
        has_viscosity = True
    else:
        eta_over_rho = None
        has_viscosity = False

    domain = _domain_spec(opts, (nx, ny, nz), (dX, dY, dZ))
    mu_form, face_average = _mu_form_options(opts, domain)
    incompressible, force_projection = _incompressible_options(opts, domain)
    projector_args = {
        "domain": None if domain is None else domain["omega"],
        "tol": float(opts.get("projection_tol", 1e-8)),
        "max_iters": int(opts.get("projection_max_iters", 4000)),
        "precondition": bool(opts.get("projection_precondition", True)),
    }
    face_form = mu_form != "local"
    if face_form:
        if stretched:
            msg = "mu_form other than 'local' is not supported with a stretched absorbing layer."
            raise ValueError(msg)
        spacing = (dX, dY, dZ)
        symmetric = mu_form == "symmetric"
        mu_faces, mu_cross = _face_coefficients(mu_field, face_average, symmetric, domain)
        eta_faces = eta_cross = None
        if has_viscosity:
            eta_faces, eta_cross = _face_coefficients(eta_field, face_average, symmetric, domain)

        def stress_slab(field, a, i0, i1, faces, cells):
            """div(stress) / rho on the planes i0 .. i1-1; ``field`` holds the planes from ``a``.

            The symmetric form needs two planes on each side, except at a wall.
            """
            b = a + field.shape[0]
            lo, hi = (max(i0 - 2, a), min(i1 + 2, b)) if symmetric else (i0 - 1, i1 + 1)
            div = stress_divergence(
                field[lo - a : hi - a],
                [f[lo : hi - (axis == 0)] for axis, f in enumerate(faces)],
                spacing,
                mu_cells=None if cells is None else cells[lo:hi],
            )
            return div[i0 - lo - 1 : i1 - lo - 1]

    if domain is not None:
        interior_3 = (slice(1, -1),) * 3
        omega_i = domain["omega"][interior_3][..., None].astype(ftype)
        normals_i = None
        if domain["normals"] is not None:
            normals_i = domain["normals"][interior_3].astype(ftype)

    # Cell-centered displacement history (central difference scheme)
    u_prev = np.zeros((nx, ny, nz, 3), dtype=ftype)
    u_curr = np.zeros_like(u_prev)
    u_next = np.zeros_like(u_prev)

    mask_center = np.zeros((nx, ny, nz), dtype=ftype)
    mask_center[1:-1, 1:-1, 1:-1] = 1.0

    dt2 = dT * dT

    initial_u = opts.get("initial_u")
    initial_v = opts.get("initial_v")
    if initial_u is not None:
        initial_u = np.asarray(initial_u, dtype=ftype)
        if initial_u.shape != u_curr.shape:
            msg = "initial_u must match shape (nx,ny,nz,3)"
            raise ValueError(msg)
        u_curr = initial_u * mask_center[Ellipsis, None]
    if initial_v is not None:
        initial_v = np.asarray(initial_v, dtype=ftype)
        if initial_v.shape != u_curr.shape:
            msg = "initial_v must match shape (nx,ny,nz,3)"
            raise ValueError(msg)
        u_prev = u_curr - dT * initial_v
        u_prev *= mask_center[Ellipsis, None]

    force_projector = None
    if force_projection == "domain":
        force_projector = DomainProjector((nx, ny, nz), (dX, dY, dZ), **projector_args)
    acc_projector = None
    if incompressible == "acc":
        acc_projector = DomainProjector(
            (nx, ny, nz), (dX, dY, dZ), warm_start=True, **projector_args
        )
        accel_all = np.zeros((nx, ny, nz, 3), dtype=np.float64)

    def project_force(fx, fy, fz):
        if force_projector is not None:
            out = force_projector(np.stack((fx, fy, fz), axis=-1))
            out = out.astype(ftype)
            return out[..., 0], out[..., 1], out[..., 2]
        fx = fx.astype(ptype, copy=True)
        fy = fy.astype(ptype, copy=True)
        fz = fz.astype(ptype, copy=True)
        out = project_vector_field(
            fx,
            fy,
            fz,
            dX,
            dY,
            dZ,
            poisson_tol,
            poisson_max_iters,
            n_threads=n_threads,
            dtype=ptype,
        )
        return tuple(comp.astype(ftype, copy=False) for comp in out)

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
        bufs = [np.empty(slab_shape, dtype=ftype) for _ in range(4)]
        if has_viscosity:
            bufs.append(np.empty((slab + 2, ny, nz, 3), dtype=ftype))
            bufs.append(np.empty(slab_shape, dtype=ftype))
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

    def laplacian_slab_stretched(field, lap, work, i0, i1):
        """Laplacian of the interior planes ``i0 .. i1-1`` on the graded grid."""
        centre = field[c]
        np.subtract(field[2:, 1:-1, 1:-1], centre, out=lap)
        np.multiply(lap, cxp[i0 - 1 : i1 - 1], out=lap)
        np.subtract(centre, field[:-2, 1:-1, 1:-1], out=work)
        np.multiply(work, cxm[i0 - 1 : i1 - 1], out=work)
        np.subtract(lap, work, out=lap)
        np.subtract(field[1:-1, 2:, 1:-1], centre, out=work)
        np.multiply(work, cyp, out=work)
        np.add(lap, work, out=lap)
        np.subtract(centre, field[1:-1, :-2, 1:-1], out=work)
        np.multiply(work, cym, out=work)
        np.subtract(lap, work, out=lap)
        np.subtract(field[1:-1, 1:-1, 2:], centre, out=work)
        np.multiply(work, czp, out=work)
        np.add(lap, work, out=lap)
        np.subtract(centre, field[1:-1, 1:-1, :-2], out=work)
        np.multiply(work, czm, out=work)
        np.subtract(lap, work, out=lap)

    def update_planes(task):  # noqa: PLR0912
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
            if face_form:
                # accel += div(stress(u)) / rho, with mu at the cell faces
                lap[...] = stress_slab(u_curr, 0, i0, i1, mu_faces, mu_cross)
                np.multiply(lap, inv_rho_i[i0 - 1 : i1 - 1], out=lap)
                np.multiply(u_curr_s[c], 2.0, out=two_u)
            elif stretched:
                laplacian_slab_stretched(u_curr_s, lap, work, i0, i1)
                np.multiply(u_curr_s[c], 2.0, out=two_u)
                np.multiply(lap, mu_over_rho_i[i0 - 1 : i1 - 1], out=lap)
            else:
                laplacian_slab(u_curr_s, lap, work, two_u)
                np.multiply(lap, mu_over_rho_i[i0 - 1 : i1 - 1], out=lap)
            np.add(lap, accel, out=accel)

            if has_viscosity:
                # accel += (eta/rho) * lap(v), v = (u_curr - u_prev) / dT
                vel = bufs[4][: m + 2]
                np.subtract(u_curr_s, u_prev_s, out=vel)
                np.divide(vel, dT, out=vel)
                # ``two_u`` is still needed, so ``2 * vel`` goes to a spare array
                if face_form:
                    if symmetric:
                        # two planes of velocity on each side, except at a wall
                        a, b = max(i0 - 2, 0), min(i1 + 2, nx)
                        vel = (u_curr[a:b] - u_prev[a:b]) / dT
                    else:
                        a = i0 - 1
                    lap[...] = stress_slab(vel, a, i0, i1, eta_faces, eta_cross)
                    np.multiply(lap, inv_rho_i[i0 - 1 : i1 - 1], out=lap)
                elif stretched:
                    laplacian_slab_stretched(vel, lap, work, i0, i1)
                    np.multiply(lap, eta_over_rho_i[i0 - 1 : i1 - 1], out=lap)
                else:
                    laplacian_slab(vel, lap, work, bufs[5][:m])
                    np.multiply(lap, eta_over_rho_i[i0 - 1 : i1 - 1], out=lap)
                np.add(accel, lap, out=accel)

            if acc_projector is not None:
                # the step is completed after the projection of the acceleration
                accel_all[i0:i1, 1:-1, 1:-1] = accel
                continue

            # u_next = 2 u_curr - u_prev + dt^2 accel
            u_next_i = u_next[i0:i1, 1:-1, 1:-1]
            np.multiply(accel, dt2, out=accel)
            np.subtract(two_u, u_prev_s[c], out=u_next_i)
            np.add(u_next_i, accel, out=u_next_i)

            if absorbing is not None:
                # u_next = u_curr + (1 - vel_damp) * exp(-sigma dT) * (u_next - u_curr)
                u_curr_i = u_curr_s[c]
                np.subtract(u_next_i, u_curr_i, out=u_next_i)
                np.multiply(u_next_i, keep_x_i[i0 - 1 : i1 - 1], out=u_next_i)
                np.multiply(u_next_i, keep_yz_i, out=u_next_i)
                np.add(u_curr_i, u_next_i, out=u_next_i)
            elif vel_damp > 0.0:
                # u_next = u_curr + (1 - vel_damp) * (u_next - u_curr)
                u_curr_i = u_curr_s[c]
                np.subtract(u_next_i, u_curr_i, out=u_next_i)
                np.multiply(u_next_i, one_minus_damp, out=u_next_i)
                np.add(u_curr_i, u_next_i, out=u_next_i)

            if domain is not None:
                # zero outside the domain; free slip removes the normal component
                np.multiply(u_next_i, omega_i[i0 - 1 : i1 - 1], out=u_next_i)
                if normals_i is not None:
                    nrm = normals_i[i0 - 1 : i1 - 1]
                    u_next_i -= nrm * np.sum(nrm * u_next_i, axis=-1, keepdims=True)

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

        if acc_projector is not None:
            # u_next = 2 u_curr - u_prev + dt^2 P(accel), then damping and the walls
            accel_p = acc_projector(accel_all)[c]
            step_i = (u_curr[c] - u_prev[c]) + dt2 * accel_p
            if absorbing is not None:
                step_i *= keep_x_i
                step_i *= keep_yz_i
            elif vel_damp > 0.0:
                step_i *= one_minus_damp
            next_i = u_curr[c] + step_i
            if domain is not None:
                next_i *= omega_i
                if normals_i is not None:
                    next_i -= normals_i * np.sum(normals_i * next_i, axis=-1, keepdims=True)
            u_next[c] = next_i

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

    if isinstance(opts.get("projection_stats"), dict):
        for name, proj in (("force", force_projector), ("acc", acc_projector)):
            if proj is not None:
                opts["projection_stats"][name] = {
                    "calls": proj.calls,
                    "iterations": proj.total_iters,
                    "worst_residual": proj.worst_residual,
                }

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

    ``opts["absorbing"]`` adds an opt-in absorbing layer on the box faces, see
    :func:`absorbing_layer`. It is differentiable. With the default strength
    the damping scales with the mean shear speed, so it depends on ``mu`` and
    ``rho``. Pass ``sigma_max`` or ``c_ref`` to remove that dependence.

    ``opts["mu_form"]`` (``"local"``, ``"conservative"`` or ``"symmetric"``)
    and ``opts["face_average"]`` act as in :func:`shear_fdtd`. They are
    differentiable with respect to ``mu`` and ``eta``.

    ``opts["domain"]`` (a boolean mask) and ``opts["domain_bc"]``
    (``"clamped"`` or ``"slip"``) confine the medium to a region, as in
    :func:`shear_fdtd`. The mask is a constant of the differentiation.

    ``opts["force_projection"]`` and ``opts["incompressible"]`` act as in
    :func:`shear_fdtd`. The JAX projection runs in single precision with the
    relative tolerance ``opts["projection_tol_jax"]`` (default 1e-6). It
    supports reverse-mode differentiation (the projector is self-adjoint) and
    not forward mode. With ``"acc"`` each step of the backward pass solves
    one more Poisson problem.

    ``opts["precision"]`` (``"single"`` or ``"double"``) sets the precision
    of the time stepping and of the JAX projections. ``"double"`` needs
    64-bit JAX (``jax.config.update("jax_enable_x64", True)`` before any
    array is created) and raises a ``ValueError`` otherwise.
    ``opts["projection_precision"] = "double"`` with single stepping applies
    to ``projection="numpy"``.

    ``opts["checkpoint_every"]`` (a positive int) bounds the memory of
    reverse-mode differentiation. The time loop is divided into segments of
    that many steps, only the state at the start of each segment is stored,
    and each segment is recomputed during the backward pass. With
    ``snapshot_stride`` the segments are the snapshot intervals. Without it
    the backward pass stores two displacement fields per time step.
    """
    _require_jax()
    # NumPy scalars are strongly typed: with 64-bit JAX enabled a np.float64 time step
    # would promote a single-precision run to double.
    dX, dY, dZ, dT = (  # noqa: N806
        v if _is_tracer(v) else float(v) for v in (dX, dY, dZ, dT)
    )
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
    ftype, ptype = _precision_options(opts, jax_solver=True)
    jtype = ftype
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
        env_t_jax = jnp.asarray(env_t, dtype=jtype).ravel()
        if env_t_jax.shape[0] != n_steps:
            msg = f"env_t length ({env_t_jax.shape[0]}) must equal n_steps ({n_steps})."
            raise ValueError(msg)
        if projection is None:
            traced_force = any(_is_tracer(b) for b in (bx, by, bz))
            projection = "jax" if traced_force else "numpy"
        if projection == "numpy":
            _z3d = np.zeros((nx, ny, nz), dtype=ftype)
            bx_3d = _z3d if bx is None else np.asarray(bx, dtype=ftype)
            by_3d = _z3d if by is None else np.asarray(by, dtype=ftype)
            bz_3d = _z3d if bz is None else np.asarray(bz, dtype=ftype)
        else:
            _z3d = jnp.zeros((nx, ny, nz), dtype=jtype)
            bx_3d = _z3d if bx is None else jnp.asarray(bx, dtype=jtype)
            by_3d = _z3d if by is None else jnp.asarray(by, dtype=jtype)
            bz_3d = _z3d if bz is None else jnp.asarray(bz, dtype=jtype)
        use_precomputed_projection = True
    else:
        bx = _prepare_body_component_jax(bx, nx, ny, nz, n_steps, ftype)
        by = _prepare_body_component_jax(by, nx, ny, nz, n_steps, ftype)
        bz = _prepare_body_component_jax(bz, nx, ny, nz, n_steps, ftype)
        use_precomputed_projection = False

    rho_field = _prepare_material_field_jax(rho, nx, ny, nz, ftype)
    mu_field = _prepare_material_field_jax(mu, nx, ny, nz, ftype)
    mu_over_rho = mu_field / rho_field
    inv_rho = 1.0 / rho_field

    eta_field = opts.get("eta", 0.0)
    if np.isscalar(eta_field) and not _is_tracer(eta_field):
        eta_scalar = float(eta_field)
        if eta_scalar != 0.0:
            eta_field = _prepare_material_field_jax(eta_scalar, nx, ny, nz, ftype)
        else:
            eta_field = None
    elif eta_field is None:
        pass
    else:
        eta_field = _prepare_material_field_jax(eta_field, nx, ny, nz, ftype)
    if eta_field is not None:
        eta_over_rho = eta_field / rho_field
        has_viscosity = True
    else:
        eta_over_rho = None
        has_viscosity = False

    absorbing = _absorbing_spec(opts.get("absorbing"), (nx, ny, nz))
    if absorbing is not None:
        c_ref = absorbing["c_ref"]
        if c_ref is None and absorbing["sigma_max"] is None:
            c_ref = jnp.sqrt(jnp.mean(mu_over_rho))
        layout = _absorbing_layout(absorbing, (dX, dY, dZ))
        sig_x, sig_y, sig_z = _absorbing_sigma(absorbing, layout, c_ref)
        sigma = sig_x[:, None, None] + sig_y[None, :, None] + sig_z[None, None, :]
        keep = (jnp.exp(-sigma * dT) * (1.0 - vel_damp)).astype(jtype)[..., None]
    if absorbing is not None and absorbing["stretch"] > 1.0:
        lap_coefs = [
            (jnp.asarray(c_plus), jnp.asarray(c_minus))
            for c_plus, c_minus in _stretched_laplacian_coefficients(layout[1], ftype)
        ]

        def laplacian(field):
            return _laplacian_center_stretched_jax(field, lap_coefs)
    else:

        def laplacian(field):
            return laplacian_center_jax(field, dX, dY, dZ)

    domain = _domain_spec(opts, (nx, ny, nz), (dX, dY, dZ))
    mu_form, face_average = _mu_form_options(opts, domain)
    incompressible, force_projection = _incompressible_options(opts, domain)
    projector_args = {
        "domain": None if domain is None else domain["omega"],
        "tol": float(opts.get("projection_tol", 1e-8)),
        "max_iters": int(opts.get("projection_max_iters", 4000)),
        "precondition": bool(opts.get("projection_precondition", True)),
    }
    face_form = mu_form != "local"
    if domain is not None:
        omega_4 = jnp.asarray(domain["omega"][..., None], dtype=jtype)
        normals_4 = None
        if domain["normals"] is not None:
            normals_4 = jnp.asarray(domain["normals"], dtype=jtype)
    if face_form:
        if absorbing is not None and absorbing["stretch"] > 1.0:
            msg = "mu_form other than 'local' is not supported with a stretched absorbing layer."
            raise ValueError(msg)
        spacing = (dX, dY, dZ)
        symmetric = mu_form == "symmetric"
        mu_faces, mu_cross = _face_coefficients(mu_field, face_average, symmetric, domain, xp=jnp)
        eta_faces = eta_cross = None
        if has_viscosity:
            eta_faces, eta_cross = _face_coefficients(
                eta_field, face_average, symmetric, domain, xp=jnp
            )
        pad_interior = ((1, 1), (1, 1), (1, 1), (0, 0))
        inv_rho_4 = inv_rho[..., None]

        def stress_term(field, faces, cells):
            div = stress_divergence(field, faces, spacing, mu_cells=cells, xp=jnp)
            return jnp.pad(div, pad_interior) * inv_rho_4

    u_prev = jnp.zeros((nx, ny, nz, 3), dtype=jtype)
    u_curr = jnp.zeros_like(u_prev)
    mask_center = jnp.zeros((nx, ny, nz), dtype=jtype).at[1:-1, 1:-1, 1:-1].set(1.0)
    mask_center_4 = mask_center[..., None]
    dt2 = dT * dT

    initial_u = opts.get("initial_u")
    initial_v = opts.get("initial_v")
    if initial_u is not None:
        initial_u = jnp.asarray(initial_u, dtype=jtype)
        if initial_u.shape != (nx, ny, nz, 3):
            msg = "initial_u must match shape (nx,ny,nz,3)"
            raise ValueError(msg)
        u_curr = initial_u * mask_center_4
    if initial_v is not None:
        initial_v = jnp.asarray(initial_v, dtype=jtype)
        if initial_v.shape != (nx, ny, nz, 3):
            msg = "initial_v must match shape (nx,ny,nz,3)"
            raise ValueError(msg)
        u_prev = (u_curr - dT * initial_v) * mask_center_4

    project_domain = None
    if force_projection == "domain" or incompressible == "acc":
        project_domain = _domain_projector_jax(
            (nx, ny, nz),
            (dX, dY, dZ),
            projector_args["domain"],
            projector_args["tol"]
            if jtype is np.float64
            else max(projector_args["tol"], float(opts.get("projection_tol_jax", 1e-6))),
            projector_args["max_iters"],
            projector_args["precondition"],
            jtype,
        )

    def project_in_domain(fx_in, fy_in, fz_in):
        out = project_domain(jnp.stack((fx_in, fy_in, fz_in), axis=-1))
        return out[..., 0], out[..., 1], out[..., 2]

    # Pre-compute or transpose body forces for scan
    if use_precomputed_projection:
        if force_projection == "domain" and projection == "numpy":
            out = DomainProjector((nx, ny, nz), (dX, dY, dZ), **projector_args)(
                np.stack((bx_3d, by_3d, bz_3d), axis=-1)
            )
            fx0, fy0, fz0 = (jnp.asarray(out[..., a], dtype=jtype) for a in range(3))
        elif force_projection == "domain" and projection == "jax":
            fx0, fy0, fz0 = project_in_domain(bx_3d, by_3d, bz_3d)
        elif projection == "numpy":
            fx0_np, fy0_np, fz0_np = project_vector_field(
                bx_3d.astype(ptype),
                by_3d.astype(ptype),
                bz_3d.astype(ptype),
                dX,
                dY,
                dZ,
                poisson_tol,
                poisson_max_iters,
                dtype=ptype,
            )
            fx0 = jnp.asarray(fx0_np, dtype=jtype)
            fy0 = jnp.asarray(fy0_np, dtype=jtype)
            fz0 = jnp.asarray(fz0_np, dtype=jtype)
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
                dtype=jtype,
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

    def _fdtd_core_faces(u_prev_s, u_curr_s, fx, fy, fz):
        """One step with mu and eta at the cell faces (opts["mu_form"])."""
        force = jnp.stack((fx, fy, fz), axis=-1)
        accel = stress_term(u_curr_s, mu_faces, mu_cross) + force * inv_rho_4
        if has_viscosity:
            vel_curr = ((u_curr_s - u_prev_s) / dT) * mask_center_4
            accel = accel + stress_term(vel_curr, eta_faces, eta_cross)
        if incompressible == "acc":
            accel = project_domain(accel)
        u_next = 2.0 * u_curr_s - u_prev_s + dt2 * accel
        if absorbing is not None:
            u_next = u_curr_s + keep * (u_next - u_curr_s)
        elif has_damping:
            u_next = u_curr_s + (1.0 - vel_damp) * (u_next - u_curr_s)
        u_next = u_next * mask_center_4
        if domain is not None:
            u_next = u_next * omega_4
            if normals_4 is not None:
                u_next = u_next - normals_4 * jnp.sum(normals_4 * u_next, axis=-1, keepdims=True)
        if return_traces:
            traces_t = u_next[ix, iy, iz, 2]
        else:
            traces_t = jnp.zeros((0,), dtype=jtype)
        return u_next, traces_t

    def _fdtd_core(u_prev_s, u_curr_s, fx, fy, fz):
        if face_form:
            return _fdtd_core_faces(u_prev_s, u_curr_s, fx, fy, fz)
        lap_u_x = laplacian(u_curr_s[..., 0])
        lap_u_y = laplacian(u_curr_s[..., 1])
        lap_u_z = laplacian(u_curr_s[..., 2])

        accel_x = mu_over_rho * lap_u_x + fx * inv_rho
        accel_y = mu_over_rho * lap_u_y + fy * inv_rho
        accel_z = mu_over_rho * lap_u_z + fz * inv_rho

        if has_viscosity:
            vel_curr = ((u_curr_s - u_prev_s) / dT) * mask_center_4
            lap_v_x = laplacian(vel_curr[..., 0])
            lap_v_y = laplacian(vel_curr[..., 1])
            lap_v_z = laplacian(vel_curr[..., 2])
            accel_x = accel_x + eta_over_rho * lap_v_x
            accel_y = accel_y + eta_over_rho * lap_v_y
            accel_z = accel_z + eta_over_rho * lap_v_z

        if incompressible == "acc":
            accel_x, accel_y, accel_z = project_in_domain(accel_x, accel_y, accel_z)

        u_next = jnp.stack(
            (
                2.0 * u_curr_s[..., 0] - u_prev_s[..., 0] + dt2 * accel_x,
                2.0 * u_curr_s[..., 1] - u_prev_s[..., 1] + dt2 * accel_y,
                2.0 * u_curr_s[..., 2] - u_prev_s[..., 2] + dt2 * accel_z,
            ),
            axis=-1,
        )
        if absorbing is not None:
            u_next = u_curr_s + keep * (u_next - u_curr_s)
        elif has_damping:
            u_next = u_curr_s + (1.0 - vel_damp) * (u_next - u_curr_s)
        u_next = u_next * mask_center_4
        if return_traces:
            traces_t = u_next[ix, iy, iz, 2]
        else:
            traces_t = jnp.zeros((0,), dtype=jtype)
        return u_next, traces_t

    def _project_step(fx_in, fy_in, fz_in):
        """Project a time-dependent force at one step."""
        if projection == "none":
            return fx_in * mask_center, fy_in * mask_center, fz_in * mask_center
        if force_projection == "domain":
            return project_in_domain(fx_in, fy_in, fz_in)
        return project_vector_field_jax(
            fx_in,
            fy_in,
            fz_in,
            dX,
            dY,
            dZ,
            poisson_tol,
            poisson_max_iters,
            dtype=jtype,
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
    dtype=np.float32,
):
    """Project a vector field to be divergence-free (Helmholtz decomposition).

    ``dtype`` is the precision of the divergence, of the gradient and of the
    result. The Poisson solve itself is always in double precision.

    The field is restricted to the interior (zeroed on the one-voxel boundary
    layer) *before* its divergence is taken, so that the divergence the
    Poisson solve removes is the divergence of the field that is actually
    returned.  Taking the divergence first and masking afterwards leaves a
    residual ``f_boundary / (2h)`` in the layer adjacent to the domain edge
    whenever the input is non-zero on the boundary layer.
    """
    nx, ny, nz = fx.shape
    mask_center = np.zeros((nx, ny, nz), dtype=dtype)
    mask_center[1:-1, 1:-1, 1:-1] = 1.0
    fx = fx.astype(dtype, copy=False) * mask_center
    fy = fy.astype(dtype, copy=False) * mask_center
    fz = fz.astype(dtype, copy=False) * mask_center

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


def _prepare_body_component_jax(comp, nx, ny, nz, n_steps, dtype=np.float32):
    _require_jax()
    if comp is None:
        return jnp.zeros((nx, ny, nz, n_steps), dtype=dtype)
    if _is_tracer(comp):
        comp = jnp.asarray(comp, dtype=dtype)
        if comp.ndim == 3:
            comp = jnp.repeat(comp[..., None], n_steps, axis=3)
    else:
        comp = np.asarray(comp, dtype=dtype)
        if comp.ndim == 3:
            comp = np.repeat(comp[..., np.newaxis], n_steps, axis=3)
    if comp.ndim != 4 or comp.shape != (nx, ny, nz, n_steps):
        msg = "Body-force component has incompatible shape."
        raise ValueError(msg)
    return jnp.asarray(comp)


def _prepare_material_field_jax(field, nx, ny, nz, dtype=np.float32):
    _require_jax()
    if _is_tracer(field):
        field = jnp.asarray(field, dtype=dtype)
        if field.ndim == 0:
            return jnp.broadcast_to(field, (nx, ny, nz))
    elif np.isscalar(field):
        return jnp.full((nx, ny, nz), float(field), dtype=dtype)
    else:
        field = jnp.asarray(np.asarray(field, dtype=dtype))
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


def _laplacian_center_stretched_jax(field, coefs):
    """Laplacian at cell centers on a graded grid (JAX).

    ``coefs`` comes from ``_stretched_laplacian_coefficients``.
    """
    (cxp, cxm), (cyp, cym), (czp, czm) = coefs
    centre = field[1:-1, 1:-1, 1:-1]
    lap_inner = (
        cxp[:, None, None] * (field[2:, 1:-1, 1:-1] - centre)
        - cxm[:, None, None] * (centre - field[:-2, 1:-1, 1:-1])
        + cyp[None, :, None] * (field[1:-1, 2:, 1:-1] - centre)
        - cym[None, :, None] * (centre - field[1:-1, :-2, 1:-1])
        + czp[None, None, :] * (field[1:-1, 1:-1, 2:] - centre)
        - czm[None, None, :] * (centre - field[1:-1, 1:-1, :-2])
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
    dtype=np.float32,
):
    """Project a vector field to be divergence-free (JAX).

    See :func:`project_vector_field`: the input is restricted to the interior
    before its divergence is taken.
    """
    _require_jax()
    nx, ny, nz = fx.shape
    mask_center = jnp.zeros((nx, ny, nz), dtype=dtype).at[1:-1, 1:-1, 1:-1].set(1.0)
    fx = jnp.asarray(fx, dtype=dtype) * mask_center
    fy = jnp.asarray(fy, dtype=dtype) * mask_center
    fz = jnp.asarray(fz, dtype=dtype) * mask_center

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


_ABSORBING_FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
_ABSORBING_PROFILES = {"linear": 1.0, "quadratic": 2.0, "cubic": 3.0}
_ABSORBING_KEYS = {"thickness", "faces", "profile", "stretch", "reflection", "sigma_max", "c_ref"}


def _dilate(mask):
    """Return the mask extended to the six neighbours of its cells."""
    out = mask.copy()
    for axis in range(3):
        hi = [slice(None)] * 3
        lo = [slice(None)] * 3
        hi[axis], lo[axis] = slice(1, None), slice(None, -1)
        out[tuple(hi)] |= mask[tuple(lo)]
        out[tuple(lo)] |= mask[tuple(hi)]
    return out


def _central_zero(f, axis, h, xp=np):
    """Central difference along ``axis`` with zero values outside the array."""
    pad = [(0, 0)] * f.ndim
    pad[axis] = (1, 1)
    g = xp.pad(f, pad)
    up = [slice(None)] * f.ndim
    dn = [slice(None)] * f.ndim
    up[axis], dn[axis] = slice(2, None), slice(None, -2)
    return (g[tuple(up)] - g[tuple(dn)]) / (2.0 * h)


class DomainProjector:
    """Divergence-free projection on a masked domain, ``P = I - D^T (D D^T)^+ D``.

    ``D f`` is the central-difference divergence of ``f`` restricted to the
    domain Omega, evaluated on Omega dilated by one cell. ``P f`` is then
    divergence-free in Omega and has no flux through its surface. ``P`` is an
    orthogonal projector, so it is its own adjoint. Without a mask the domain
    is the interior of the box and the divergence is evaluated there, which
    is the operator of :func:`project_vector_field`.

    The system ``(D D^T) p = D f`` is solved by conjugate gradients in double
    precision, optionally preconditioned with the inverse of the symbol of
    ``D D^T`` on the periodic box (two FFTs per iteration).

    Parameters
    ----------
    shape : (nx, ny, nz)
    spacing : (dX, dY, dZ)
    domain : bool array, optional
    tol : float
        Relative residual at which CG stops.
    max_iters : int
    precondition : bool
    warm_start : bool
        Start CG from the pressure of the previous call. Useful when the
        projector is applied to the acceleration of consecutive time steps.

    Attributes
    ----------
    last_iters, total_iters, calls : int
    worst_residual : float
        Largest final relative residual among the calls that did not stop on
        the absolute floor.

    """

    def __init__(
        self,
        shape,
        spacing,
        domain=None,
        tol=1e-8,
        max_iters=4000,
        *,
        precondition=True,
        warm_start=False,
    ) -> None:
        self.shape = tuple(shape)
        self.spacing = tuple(float(d) for d in spacing)
        interior = np.zeros(self.shape, dtype=bool)
        interior[1:-1, 1:-1, 1:-1] = True
        if domain is None:
            omega, support = interior, interior
        else:
            omega = np.asarray(domain, dtype=bool) & interior
            support = _dilate(omega)
        self.omega = omega.astype(np.float64)
        self.support = support.astype(np.float64)
        self.tol, self.max_iters = float(tol), int(max_iters)
        self.warm_start = bool(warm_start)
        self._pressure = None
        self._symbol_inv = (
            _projector_symbol_inverse(self.shape, self.spacing) if precondition else None
        )
        self.last_iters = self.total_iters = self.calls = 0
        self.worst_residual = 0.0

    def div(self, f):
        """``D f`` for ``f`` of shape (nx, ny, nz, 3)."""
        g = f * self.omega[..., None]
        out = sum(_central_zero(g[..., a], a, self.spacing[a]) for a in range(3))
        return out * self.support

    def div_adjoint(self, p):
        """``D^T p``, shape (nx, ny, nz, 3)."""
        q = p * self.support
        out = np.stack([-_central_zero(q, a, self.spacing[a]) for a in range(3)], axis=-1)
        return out * self.omega[..., None]

    def _precondition(self, r):
        if self._symbol_inv is None:
            return r
        spectrum = np.fft.rfftn(r * self.support) * self._symbol_inv
        return np.fft.irfftn(spectrum, s=self.shape, axes=(0, 1, 2)) * self.support

    def solve(self, rhs, x0=None, abs_floor=0.0):
        """Solve ``(D D^T) p = rhs`` by (preconditioned) conjugate gradients.

        Stops at the relative residual ``tol``, or when the residual norm is
        below ``abs_floor``. The floor is needed when ``rhs`` is the
        divergence of a field that is already nearly divergence-free, where
        the right-hand side is at the level of rounding and a relative test
        cannot be met.
        """

        def matvec(x):
            return self.div(self.div_adjoint(x))

        r0 = max(float(np.sum(rhs * rhs)), 1e-300)
        x = np.zeros_like(rhs) if x0 is None else x0.copy()
        r = rhs - matvec(x) if x0 is not None else rhs.copy()
        rs = float(np.sum(r * r))
        if x0 is not None and rs > r0:  # the warm start is worse than zero
            x, r, rs = np.zeros_like(rhs), rhs.copy(), r0
        floor2 = abs_floor**2
        z = self._precondition(r)
        p = z.copy()
        rz = float(np.sum(r * z))
        it = 0
        x_best, rs_best = None, rs
        while it < self.max_iters and np.sqrt(rs / r0) >= self.tol and rs >= floor2:
            a_p = matvec(p)
            den = float(np.sum(p * a_p))
            if (
                den <= 0.0 or rs > 1e4 * rs_best
            ):  # breakdown on a right-hand side of rounding errors
                break
            alpha = rz / den
            x += alpha * p
            r -= alpha * a_p
            rs = float(np.sum(r * r))
            if rs > rs_best:
                if x_best is None:
                    x_best = x - alpha * p
            else:
                x_best, rs_best = None, rs
            z = self._precondition(r)
            rz_new = float(np.sum(r * z))
            p = z + (rz_new / rz) * p
            rz = rz_new
            it += 1
        if x_best is not None:  # the residual rose after its minimum
            x, rs = x_best, rs_best
        self.last_iters = it
        self.total_iters += it
        self.calls += 1
        if rs >= floor2:
            self.worst_residual = max(self.worst_residual, float(np.sqrt(rs / r0)))
        return x

    def __call__(self, f, *, floor=True) -> np.ndarray:
        """Return ``P f`` for ``f`` of shape (nx, ny, nz, 3), in double precision.

        ``floor`` adds the absolute stopping level
        ``max(tol * 1e-6, 10 eps) * |f| / min(spacing)`` (see :meth:`solve`), which only
        acts when ``f`` is already nearly divergence-free.
        """
        f = np.asarray(f, dtype=np.float64) * self.omega[..., None]
        abs_floor = 0.0
        if floor:
            level = max(self.tol * 1e-6, 10 * np.finfo(np.float64).eps)
            abs_floor = level * float(np.sqrt(np.sum(f * f))) / min(self.spacing)
        x0 = self._pressure if self.warm_start else None
        pressure = self.solve(self.div(f), x0=x0, abs_floor=abs_floor)
        if self.warm_start:
            self._pressure = pressure
        return f - self.div_adjoint(pressure)


def _projector_symbol_inverse(shape, spacing):
    """Pseudo-inverse of the symbol of ``D D^T`` (central differences) on the periodic box."""
    lam = 0.0
    for axis, (n, d) in enumerate(zip(shape, spacing, strict=True)):
        freq = np.fft.rfftfreq(n) if axis == 2 else np.fft.fftfreq(n)
        view = [1, 1, 1]
        view[axis] = -1
        lam = lam + (np.sin(2.0 * np.pi * freq) ** 2 / d**2).reshape(view)
    return np.where(lam > 1e-9 * lam.max(), 1.0 / np.where(lam > 0, lam, 1.0), 0.0)


def _domain_projector_jax(shape, spacing, domain, tol, max_iters, precondition, dtype=np.float32):
    """JAX version of :class:`DomainProjector`, in the precision ``dtype``.

    Returns ``project(f)`` giving ``P f`` for ``f`` of shape (nx, ny, nz, 3).
    It is differentiable in reverse mode: the projector is self-adjoint, so
    the cotangent is projected in the same way. CG stops at the relative
    residual ``tol`` or at the absolute level
    ``max(tol * 1e-6, 10 eps) * |f| / min(spacing)``, and returns the iterate of
    lowest residual.
    """
    interior = np.zeros(shape, dtype=bool)
    interior[1:-1, 1:-1, 1:-1] = True
    if domain is None:
        omega_np, support_np = interior, interior
    else:
        omega_np = np.asarray(domain, dtype=bool) & interior
        support_np = _dilate(omega_np)
    omega = jnp.asarray(omega_np, dtype=dtype)
    support = jnp.asarray(support_np, dtype=dtype)
    symbol_inv = (
        jnp.asarray(_projector_symbol_inverse(shape, spacing), dtype=dtype)
        if precondition
        else None
    )
    h_min = min(spacing)
    level = max(tol * 1e-6, 10 * float(np.finfo(dtype).eps))

    def div(f):
        g = f * omega[..., None]
        return sum(_central_zero(g[..., a], a, spacing[a], xp=jnp) for a in range(3)) * support

    def div_adjoint(p):
        q = p * support
        out = jnp.stack([-_central_zero(q, a, spacing[a], xp=jnp) for a in range(3)], axis=-1)
        return out * omega[..., None]

    def matvec(x):
        return div(div_adjoint(x))

    def precond(r):
        if symbol_inv is None:
            return r
        return jnp.fft.irfftn(jnp.fft.rfftn(r * support) * symbol_inv, s=shape) * support

    def core(f):
        f = f * omega[..., None]
        rhs = div(f)
        # scaled so that the sums of squares stay in the range of single precision
        scale = jnp.maximum(jnp.sqrt(jnp.sum(rhs * rhs)), 1e-30)
        r = rhs / scale
        floor2 = (level * jnp.sqrt(jnp.sum(f * f)) / h_min / scale) ** 2
        r0 = jnp.sum(r * r)
        x = jnp.zeros_like(r)
        z = precond(r)

        def cond(state):
            _, _, _, _, rs, it, ok, _, rs_best = state
            go = ok & (it < max_iters) & (rs > 0) & (rs <= 1e4 * rs_best)
            return go & (jnp.sqrt(rs / r0) >= tol) & (rs >= floor2)

        def body(state):
            x, r, p, rz, rs, it, ok, x_best, rs_best = state
            a_p = matvec(p)
            den = jnp.sum(p * a_p)
            good = den > 0
            alpha = jnp.where(good, rz / jnp.where(good, den, 1.0), 0.0)
            x = x + alpha * p
            r = r - alpha * a_p
            rs = jnp.sum(r * r)
            better = rs <= rs_best
            x_best = jnp.where(better, x, x_best)
            rs_best = jnp.where(better, rs, rs_best)
            z = precond(r)
            rz_new = jnp.sum(r * z)
            p = z + (rz_new / jnp.where(rz != 0, rz, 1.0)) * p
            return x, r, p, rz_new, rs, it + 1, good, x_best, rs_best

        state = (x, r, z, jnp.sum(r * z), r0, jnp.asarray(0), jnp.asarray(True), x, r0)
        *_, pressure, _ = lax.while_loop(cond, body, state)
        return f - div_adjoint(pressure * scale)

    @jax.custom_vjp
    def project(f):
        return core(f)

    def project_fwd(f):
        return core(f), None

    def project_bwd(_, cotangent):
        return (core(cotangent),)

    project.defvjp(project_fwd, project_bwd)
    return project


def _precision_options(opts, *, jax_solver=False):
    """Return the dtypes of the time stepping and of the projection."""
    names = {"single": np.float32, "double": np.float64}
    precision = opts.get("precision", "single")
    if precision not in names:
        msg = "opts['precision'] must be 'single' or 'double'."
        raise ValueError(msg)
    projection = opts.get("projection_precision", precision)
    if projection not in names:
        msg = "opts['projection_precision'] must be 'single' or 'double'."
        raise ValueError(msg)
    if precision == "double" and projection == "single":
        msg = "opts['projection_precision'] = 'single' is not available with double stepping."
        raise ValueError(msg)
    if jax_solver and precision == "double" and not jax.config.jax_enable_x64:
        msg = (
            "opts['precision'] = 'double' needs 64-bit JAX. Call "
            "jax.config.update('jax_enable_x64', True) before any JAX array is created, "
            "or set the environment variable JAX_ENABLE_X64=1."
        )
        raise ValueError(msg)
    return names[precision], names[projection]


def _incompressible_options(opts, domain):
    mode = opts.get("incompressible", "force")
    if mode not in {"force", "acc"}:
        msg = "opts['incompressible'] must be 'force' or 'acc'."
        raise ValueError(msg)
    force_projection = opts.get("force_projection")
    if force_projection is None:
        force_projection = "box" if domain is None else "domain"
    if force_projection not in {"box", "domain"}:
        msg = "opts['force_projection'] must be 'box' or 'domain'."
        raise ValueError(msg)
    if force_projection == "domain" and domain is None:
        msg = "opts['force_projection'] = 'domain' needs opts['domain']."
        raise ValueError(msg)
    if mode == "acc" and domain is not None and force_projection == "box":
        msg = "opts['incompressible'] = 'acc' with a domain needs force_projection 'domain'."
        raise ValueError(msg)
    return mode, force_projection


def _mu_form_options(opts, domain=None):
    mu_form = opts.get("mu_form")
    if mu_form is None:
        mu_form = "local" if domain is None else "conservative"
    if mu_form not in {"local", "conservative", "symmetric"}:
        msg = "opts['mu_form'] must be 'local', 'conservative' or 'symmetric'."
        raise ValueError(msg)
    if domain is not None and mu_form == "local":
        msg = "opts['domain'] needs mu_form 'conservative' or 'symmetric'."
        raise ValueError(msg)
    face_average = opts.get("face_average", "harmonic")
    if face_average not in {"harmonic", "arithmetic"}:
        msg = "opts['face_average'] must be 'harmonic' or 'arithmetic'."
        raise ValueError(msg)
    return mu_form, face_average


def _smooth_mask(mask, sigma=1.0):
    """Gaussian filter of a mask along the three axes (cut at 4 sigma, edge values mirrored)."""
    radius = int(4.0 * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    out = mask.astype(np.float64)
    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="symmetric")
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for k, weight in enumerate(kernel):
            sl = [slice(None)] * 3
            sl[axis] = slice(k, k + n)
            acc += weight * padded[tuple(sl)]
        out = acc
    return out


def domain_boundary(omega, spacing=(1.0, 1.0, 1.0)):
    """Boundary cells of a domain mask and their outward unit normals.

    A boundary cell is a cell of the domain with at least one of its six
    neighbours outside. The normal is minus the normalized gradient of the
    mask smoothed with a Gaussian of one cell.

    Returns
    -------
    boundary : bool array (nx, ny, nz)
    normals : float32 array (nx, ny, nz, 3), zero away from the boundary cells

    """
    omega = np.asarray(omega, dtype=bool)
    inside = omega.copy()
    for axis in range(3):
        for shift in (1, -1):
            neighbour = np.roll(omega, shift, axis)
            edge = [slice(None)] * 3
            edge[axis] = 0 if shift == 1 else -1
            neighbour[tuple(edge)] = False
            inside &= neighbour
    boundary = omega & ~inside
    smooth = _smooth_mask(omega)
    grad = np.stack([np.gradient(smooth, axis=a) / spacing[a] for a in range(3)], axis=-1)
    norm = np.linalg.norm(grad, axis=-1, keepdims=True) + 1e-12
    normals = np.where(boundary[..., None], -grad / norm, 0.0).astype(np.float32)
    return boundary, normals


def _domain_spec(opts, shape, spacing):
    omega = opts.get("domain")
    bc = opts.get("domain_bc", "clamped")
    if bc not in {"clamped", "slip"}:
        msg = "opts['domain_bc'] must be 'clamped' or 'slip'."
        raise ValueError(msg)
    if omega is None:
        return None
    omega = np.array(omega, dtype=bool)
    if omega.shape != tuple(shape):
        msg = f"opts['domain'] must have shape {tuple(shape)}, got {omega.shape}."
        raise ValueError(msg)
    # the outer layer of the box stays clamped
    for axis in range(3):
        edge = [slice(None)] * 3
        for index in (0, -1):
            edge[axis] = index
            omega[tuple(edge)] = False
    remove_normal = bc == "slip" and bool(opts.get("slip_normal_removal", True))
    normals = domain_boundary(omega, spacing)[1] if remove_normal else None
    return {"omega": omega, "bc": bc, "normals": normals}


def _face_coefficients(field, face_average, symmetric, domain, xp=np):
    """Face values of ``field`` and, for the symmetric form, the cell values of the additional part.

    With a domain, a face between two cells of the domain keeps its average.
    A face between the domain and the outside has the value of the inside
    cell for "clamped" (the outside cell holds a zero displacement) and zero
    for "slip" (no stress crosses the surface). Other faces are zero.
    """
    faces = face_average_fields(field, face_average, xp=xp)
    if domain is not None:
        omega = domain["omega"]
        for axis in range(3):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            a, b = omega[lo], omega[hi]
            if domain["bc"] == "slip":
                faces[axis] = xp.where(a & b, faces[axis], 0.0)
            else:
                inside = xp.where(a, field[lo], field[hi])
                faces[axis] = xp.where(a & b, faces[axis], xp.where(a ^ b, inside, 0.0))
    cells = None
    if symmetric:
        if domain is None:
            cells = cross_term_modulus(field, faces, face_average, xp=xp)
        else:
            # the smallest face value keeps the operator negative semi-definite
            cells = cross_term_modulus(xp.where(domain["omega"], field, 0.0), faces, xp=xp)
    return faces, cells


def face_average_fields(field, average="harmonic", xp=np):
    """Average a cell-centered field to the faces between neighbouring cells.

    Returns three arrays of shapes ``(nx-1, ny, nz)``, ``(nx, ny-1, nz)`` and
    ``(nx, ny, nz-1)``. The harmonic average ``2ab/(a+b)`` is the effective
    modulus of two half cells in series, and it is zero when either cell has a
    zero value, so that no shear stress crosses the face of a fluid cell. The
    arithmetic average is ``(a+b)/2``.
    """
    faces = []
    for axis in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        a, b = field[tuple(lo)], field[tuple(hi)]
        if average == "arithmetic":
            faces.append(0.5 * (a + b))
        else:
            total = a + b
            safe = xp.where(total > 0, total, 1.0)
            faces.append(xp.where(total > 0, 2.0 * a * b / safe, 0.0))
    return faces


def cross_term_modulus(field, mu_faces, average="harmonic", xp=np):
    """Cell values of the modulus for the grad-div part of the symmetric form.

    The symmetric operator of :func:`stress_divergence` is negative
    semi-definite when this value does not exceed the mean of the face values
    on any pair of opposite faces. With the arithmetic face average the cell
    value itself satisfies this. With the harmonic average the smallest of the
    six face values is used. That value is zero in a fluid cell and in the
    solid cells next to it, and it differs from the cell value by a term of
    first order in the grid spacing where the modulus has a gradient.
    """
    if average == "arithmetic":
        return field
    big = xp.max(field)
    out = field
    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (0, 1)
        out = xp.minimum(out, xp.pad(mu_faces[axis], pad, constant_values=big))
        pad[axis] = (1, 0)
        out = xp.minimum(out, xp.pad(mu_faces[axis], pad, constant_values=big))
    return out


def stress_divergence(u, mu_faces, spacing, *, mu_cells=None, xp=np):
    """Divergence of the shear stress with the modulus given at the cell faces.

    Without ``mu_cells`` the result is ``div(mu grad u)`` for each component.
    The gradient across a face is the difference of the two neighbouring
    cells, so for uniform ``mu`` this is ``mu`` times the 7-point Laplacian.

    With ``mu_cells`` the result is ``div(mu (grad u + grad u^T))``, the
    divergence of the deviatoric stress ``2 mu eps``. The additional part,
    ``d_j (mu d_i u_j)`` summed over ``j``, uses central differences at the
    cell centres for both derivatives, with the modulus ``mu_cells``, see
    :func:`cross_term_modulus`. These are the differences of
    :func:`divergence_center` and :func:`gradient_center`, so for a uniform
    modulus the additional part is the discrete gradient of the discrete
    divergence, and it vanishes for a field that
    :func:`project_vector_field` has made divergence-free. The operator is
    self-adjoint for fields that are zero on the walls.

    Parameters
    ----------
    u : array (n0, ny, nz, 3)
        Displacement (or velocity) including one layer of cells around the
        cells where the result is wanted.
    mu_faces : sequence of three arrays
        Face values as returned by :func:`face_average_fields` for the same
        cells, shapes ``(n0-1, ny, nz)``, ``(n0, ny-1, nz)``, ``(n0, ny, nz-1)``.
    spacing : (dX, dY, dZ)
    mu_cells : array (n0, ny, nz), optional
        Selects the symmetric form.
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    array (n0-2, ny-2, nz-2, 3)
        With ``mu_cells`` the outer layer of ``u`` must be a clamped wall
        (zero values). Next to an outer layer that is not a wall, the first
        layer of the result is not valid and must be discarded.

    """
    interior = slice(1, -1)
    out = None
    for j in range(3):
        d_j = spacing[j]
        hi = [slice(None)] * 4
        lo = [slice(None)] * 4
        hi[j], lo[j] = slice(1, None), slice(None, -1)
        hi, lo = tuple(hi), tuple(lo)
        flux = mu_faces[j][..., None] * ((u[hi] - u[lo]) / d_j)  # mu d_j u_i on the j-faces
        div = (flux[hi] - flux[lo]) / d_j  # cells 1 .. n-2 along j
        crop = [interior] * 3 + [slice(None)]
        crop[j] = slice(None)
        div = div[tuple(crop)]
        out = div if out is None else out + div
    if mu_cells is None:
        return out

    def central(field, axis):
        """Central difference along ``axis``, zero on the outer layer."""
        up = [slice(None)] * 3
        dn = [slice(None)] * 3
        up[axis], dn[axis] = slice(2, None), slice(None, -2)
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        return xp.pad((field[tuple(up)] - field[tuple(dn)]) / (2.0 * spacing[axis]), pad)

    inner = (interior,) * 3
    extra = []
    for i in range(3):
        total = None
        for j in range(3):
            term = central(mu_cells * central(u[..., j], i), j)[inner]
            total = term if total is None else total + term
        extra.append(total)
    return out + xp.stack(extra, axis=-1)


def _absorbing_spec(spec, shape):  # noqa: PLR0912
    """Validate ``opts["absorbing"]`` and return a normalized dict, or None when off."""
    if spec is None or spec is False:
        return None
    if spec is True:
        spec = {}
    elif isinstance(spec, (int, np.integer)):
        spec = {"thickness": int(spec)}
    elif not isinstance(spec, dict):
        msg = "opts['absorbing'] must be None, True, an int (thickness) or a dict."
        raise TypeError(msg)
    unknown = set(spec) - _ABSORBING_KEYS
    if unknown:
        msg = f"Unknown absorbing option(s) {sorted(unknown)}; allowed: {sorted(_ABSORBING_KEYS)}."
        raise ValueError(msg)

    thickness = spec.get("thickness", 20)
    if isinstance(thickness, (int, np.integer)):
        thickness = (int(thickness),) * 3
    thickness = tuple(int(t) for t in thickness)
    if len(thickness) != 3 or min(thickness) < 1:
        msg = "absorbing thickness must be a positive int or three positive ints (x, y, z)."
        raise ValueError(msg)

    faces = spec.get("faces", _ABSORBING_FACES)
    if isinstance(faces, dict):
        faces = [name for name, on in faces.items() if on]
    elif isinstance(faces, str):
        faces = [faces]
    faces = tuple(faces)
    bad = set(faces) - set(_ABSORBING_FACES)
    if bad:
        msg = f"Unknown absorbing face(s) {sorted(bad)}; allowed: {_ABSORBING_FACES}."
        raise ValueError(msg)
    if not faces:
        return None

    profile = spec.get("profile", "quadratic")
    if profile != "cosine":
        power = _ABSORBING_PROFILES.get(profile, profile)
        if isinstance(power, str) or not float(power) > 0.0:
            msg = (
                "absorbing profile must be 'linear', 'quadratic', 'cubic', 'cosine' "
                "or a positive exponent."
            )
            raise ValueError(msg)
        profile = float(power)

    for axis, name in enumerate("xyz"):
        n_faces = (f"{name}-" in faces) + (f"{name}+" in faces)
        if n_faces * thickness[axis] > shape[axis] - 2:
            msg = (
                f"absorbing layers on the {name} faces ({n_faces} x {thickness[axis]} voxels) "
                f"do not fit in {shape[axis]} voxels."
            )
            raise ValueError(msg)

    stretch = float(spec.get("stretch", 6.0))
    if not stretch >= 1.0:
        msg = "absorbing stretch must be >= 1."
        raise ValueError(msg)
    sigma_max = spec.get("sigma_max")
    reflection = spec.get("reflection", 0.2)
    if sigma_max is None and not _is_tracer(reflection) and not 0.0 < float(reflection) <= 1.0:
        msg = "absorbing reflection must lie in (0, 1]."
        raise ValueError(msg)
    return {
        "shape": tuple(shape),
        "thickness": thickness,
        "faces": faces,
        "profile": profile,
        "stretch": stretch,
        "reflection": reflection,
        "sigma_max": sigma_max,
        "c_ref": spec.get("c_ref"),
    }


def _absorbing_layout(spec, spacing):
    """Ramp weight (0 outside the layer, 1 at the wall) and cell width along each axis."""
    weights, widths = [], []
    for axis, name in enumerate("xyz"):
        n, thick = spec["shape"][axis], spec["thickness"][axis]
        depth = np.zeros(n, dtype=np.float64)
        ramp = np.arange(thick, 0, -1, dtype=np.float64) / thick
        if f"{name}-" in spec["faces"]:
            depth[:thick] = ramp
        if f"{name}+" in spec["faces"]:
            depth[n - thick :] = ramp[::-1]
        if spec["profile"] == "cosine":
            weight = np.sin(0.5 * np.pi * depth) ** 2
        else:
            weight = depth ** spec["profile"]
        weights.append(weight)
        widths.append(spacing[axis] * (1.0 + (spec["stretch"] - 1.0) * weight))
    return tuple(weights), tuple(widths)


def _absorbing_sigma(spec, layout, c_ref):
    """Damping rate sigma [1/s] along each axis.

    The arrays are NumPy arrays unless ``c_ref``, ``sigma_max`` or
    ``reflection`` is a JAX tracer.
    """
    weights, widths = layout
    out = []
    for axis, name in enumerate("xyz"):
        weight, width = weights[axis], widths[axis]
        if spec["sigma_max"] is not None:
            out.append(spec["sigma_max"] * weight)
            continue
        # A plane wave at normal incidence keeps the amplitude
        # exp(-integral(sigma dx) / c) after crossing one layer twice.
        thick = spec["thickness"][axis]
        if f"{name}-" in spec["faces"]:
            integral = float(np.sum(weight[:thick] * width[:thick]))
        elif f"{name}+" in spec["faces"]:
            integral = float(np.sum(weight[-thick:] * width[-thick:]))
        else:
            out.append(weight)  # no layer on this axis, the weight is zero
            continue
        reflection = spec["reflection"]
        log_inv_r = -jnp.log(reflection) if _is_tracer(reflection) else -np.log(float(reflection))
        out.append((c_ref * log_inv_r / integral) * weight)
    return tuple(out)


def _stretched_laplacian_coefficients(widths, dtype=np.float32):
    """Second-difference weights on the graded grid, for interior nodes only.

    Along an axis with centre-to-centre distances ``d_minus`` and ``d_plus``
    the second derivative at node i is
    ``c_plus[i] * (u[i+1] - u[i]) - c_minus[i] * (u[i] - u[i-1])`` with
    ``c_plus = 2 / ((d_minus + d_plus) * d_plus)`` and
    ``c_minus = 2 / ((d_minus + d_plus) * d_minus)``.  On a uniform grid both
    equal ``1 / dx**2``.
    """
    out = []
    for width in widths:
        dist = 0.5 * (width[1:] + width[:-1])
        d_minus, d_plus = dist[:-1], dist[1:]
        c_plus = (2.0 / ((d_minus + d_plus) * d_plus)).astype(dtype)
        c_minus = (2.0 / ((d_minus + d_plus) * d_minus)).astype(dtype)
        out.append((c_plus, c_minus))
    return out


def absorbing_layer(shape, spacing, dT, c_ref, absorbing=True, vel_damp=0.0):
    """Geometry and damping of the absorbing layer of ``shear_fdtd``.

    The layer occupies ``thickness`` voxels next to the selected box faces
    and combines two things.

    - Grid stretching. The cell width grows from the grid spacing at the
      inner edge of the layer to ``stretch`` times the spacing at the wall,
      and the Laplacians of the update use the graded spacing. The clamped
      wall is therefore farther away than the voxel count suggests, which
      removes most of the wall effect on slow, nearly static motion.
    - Graded velocity damping. Each step the solvers replace ``u_next`` by
      ``u_curr + keep * (u_next - u_curr)`` with
      ``keep = (1 - vel_damp) * exp(-sigma * dT)``, the exact decay of
      ``dv/dt = -sigma v`` over one step, which is stable for any ``sigma``.
      The rate ``sigma`` is zero at the inner edge and rises to ``sigma_max``
      at the wall. In edges and corners the rates of the faces add.

    The walls stay clamped and the force projection is unchanged. The
    displacement inside the layer lives on the stretched grid, so discard it
    (see ``interior`` below) before computing strain with the grid spacing,
    and keep the body force out of the layer.

    ``absorbing`` is ``True`` (defaults), an int (thickness) or a dict with

    - ``thickness`` (20): layer thickness in voxels, an int or ``(tx, ty, tz)``.
    - ``faces`` (all six): faces with a layer, any of ``"x-", "x+", "y-",
      "y+", "z-", "z+"`` as a sequence, or a dict of booleans. The other
      faces stay plain clamped walls.
    - ``profile`` (``"quadratic"``): ramp of the stretch and of the damping,
      ``"linear"``, ``"quadratic"``, ``"cubic"``, ``"cosine"`` (raised
      cosine) or a positive exponent ``p`` for ``depth**p``.
    - ``stretch`` (6.0): cell width at the wall divided by the grid spacing.
      1 gives a damping layer on the regular grid.
    - ``reflection`` (0.2): damping strength, given as the amplitude that a
      plane wave of speed ``c_ref`` at normal incidence keeps after crossing
      the layer twice. Smaller values damp harder. 1 switches the damping off.
    - ``sigma_max``: damping strength given directly in 1/s. Overrides
      ``reflection``.
    - ``c_ref``: shear speed [m/s] used with ``reflection``. The solvers
      default to ``sqrt(mean(mu / rho))``.

    Parameters
    ----------
    shape : (nx, ny, nz)
    spacing : (dX, dY, dZ)
    dT : float
    c_ref : float
        Reference shear speed, used when ``absorbing`` has no ``c_ref`` or
        ``sigma_max``.
    absorbing : bool, int or dict
    vel_damp : float

    Returns
    -------
    dict
        ``keep`` : float32 array (nx, ny, nz), the factor applied by the
        solvers; it equals ``1 - vel_damp`` outside the layer.
        ``widths`` : three 1-D arrays, the cell width along each axis.
        ``interior`` : tuple of three slices selecting the voxels outside
        the layer.

    """
    spec = _absorbing_spec(absorbing, shape)
    if spec is None:
        return {
            "keep": np.full(shape, 1.0 - vel_damp, dtype=np.float32),
            "widths": tuple(np.full(n, float(h)) for n, h in zip(shape, spacing, strict=True)),
            "interior": (slice(None),) * 3,
        }
    if spec["c_ref"] is not None:
        c_ref = spec["c_ref"]
    layout = _absorbing_layout(spec, spacing)
    sig_x, sig_y, sig_z = _absorbing_sigma(spec, layout, c_ref)
    sigma = sig_x[:, None, None] + sig_y[None, :, None] + sig_z[None, None, :]
    interior = tuple(
        slice(
            spec["thickness"][axis] if f"{name}-" in spec["faces"] else 0,
            shape[axis] - spec["thickness"][axis] if f"{name}+" in spec["faces"] else shape[axis],
        )
        for axis, name in enumerate("xyz")
    )
    return {
        "keep": (np.exp(-sigma * dT) * (1.0 - vel_damp)).astype(np.float32),
        "widths": layout[1],
        "interior": interior,
    }


def hann1d(n):
    """Return a 1D Hann window of length n."""
    if n <= 1:
        return np.ones((n,), dtype=np.float32)
    return np.hanning(n).astype(np.float32)


def _prepare_body_component(comp, nx, ny, nz, n_steps, dtype=np.float32):
    if comp is None:
        return np.zeros((nx, ny, nz, n_steps), dtype=dtype)
    comp = np.asarray(comp, dtype=dtype)
    if comp.ndim == 3:
        comp = np.repeat(comp[..., np.newaxis], n_steps, axis=3)
    if comp.ndim != 4 or comp.shape != (nx, ny, nz, n_steps):
        msg = "Body-force component has incompatible shape."
        raise ValueError(msg)
    return comp


def _prepare_material_field(field, nx, ny, nz, dtype=np.float32):
    if np.isscalar(field):
        return np.full((nx, ny, nz), float(field), dtype=dtype)
    field = np.asarray(field, dtype=dtype)
    if field.shape != (nx, ny, nz):
        msg = "Material field has incompatible shape."
        raise ValueError(msg)
    return field
