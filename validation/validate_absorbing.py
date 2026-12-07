"""Absorbing-layer validation against a large clamped box.

A Gaussian axial push (x component) is applied for 3.6 ms and the medium then
relaxes for 1.8 ms.  The same push is simulated

- in a large clamped reference box (``--ref`` voxels on a side),
- in small clamped boxes without a layer, and
- in small boxes made of a ``CORE``-voxel interior plus an absorbing layer of
  10, 20 or 30 voxels on every face (default layer, stretching only and
  damping only).

All boxes are concentric, so the central ``CORE**3`` voxels are shared.  The
displacement and the von Mises strain are compared there at 18 frames (every
0.3 ms).  Each run projects its own force in its own box.

    python validation/validate_absorbing.py --out validation/absorbing_run

Results are written to ``<out>/summary.json``.  Runs already present in
``<out>`` are reused.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from shearwave import compute_strain_invariants, compute_strain_tensor, shear_fdtd

RHO, MU, ETA = 1000.0, 4580.0, 0.5  # shear speed 2.14 m/s
DX, DT = 0.3e-3, 4e-6
PUSH_STEPS, RELAX_STEPS, FRAME_EVERY = 900, 450, 75
N_STEPS = PUSH_STEPS + RELAX_STEPS  # 5.4 ms
CORE = 60  # shared interior, voxels (18 mm)
EDGE = 2  # voxels dropped at the rim of the core before comparing
BAND = 13  # 3.9 mm band at the rim of the compared region
AX_MM, LAT_MM = 4.0, 1.5  # 1/e half-widths of the push
F0 = 1.0e4  # N/m^3


def push(n):
    """Gaussian axial body force centred in an ``n**3`` box."""
    x = (np.arange(n) - (n - 1) / 2.0) * DX
    gx = np.exp(-((x / (AX_MM * 1e-3)) ** 2))
    gl = np.exp(-((x / (LAT_MM * 1e-3)) ** 2))
    return (F0 * gx[:, None, None] * gl[None, :, None] * gl[None, None, :]).astype(np.float32)


def run(n, absorbing, n_threads, poisson_max_iters):
    """Return (frames of u on the core, wall seconds, seconds per step)."""
    lo = (n - CORE) // 2
    core = (slice(lo, lo + CORE),) * 3
    env_t = np.zeros(N_STEPS, dtype=np.float32)
    env_t[:PUSH_STEPS] = 1.0
    frames = []
    marks = []

    def callback(it, u):
        if it == 0 or it == N_STEPS - 1:
            marks.append(time.perf_counter())
        if (it + 1) % FRAME_EVERY == 0:
            frames.append(u[core].copy())

    opts = {
        "env_t": env_t,
        "eta": ETA,
        "poisson_tol": 1e-6,
        "poisson_max_iters": poisson_max_iters,
        "n_threads": n_threads,
    }
    if absorbing is not None:
        opts["absorbing"] = absorbing
    t0 = time.perf_counter()
    shear_fdtd(push(n), None, None, RHO, MU, DX, DX, DX, DT, N_STEPS, opts=opts, callback=callback)
    wall = time.perf_counter() - t0
    return np.stack(frames), wall, (marks[1] - marks[0]) / (N_STEPS - 1)


def von_mises(frames):
    out = []
    for u in frames:
        eps = compute_strain_tensor(u[..., 0], u[..., 1], u[..., 2], DX, DX, DX)
        out.append(compute_strain_invariants(eps)["von_mises"])
    return np.stack(out)


def rel(a, b):
    return float(np.linalg.norm((a - b).ravel()) / np.linalg.norm(b.ravel()))


def compare(frames, ref_frames):
    """Errors of a run against the reference on the shared interior."""
    inner = (slice(None),) + (slice(EDGE, CORE - EDGE),) * 3
    u, u_ref = frames[inner], ref_frames[inner]
    vm, vm_ref = von_mises(frames)[inner], von_mises(ref_frames)[inner]
    rms, rms_ref = np.sqrt((vm**2).mean(0)), np.sqrt((vm_ref**2).mean(0))
    m = CORE - 2 * EDGE
    idx = np.minimum(np.arange(m), m - 1 - np.arange(m))
    depth = np.minimum.reduce(np.meshgrid(idx, idx, idx, indexing="ij"))
    band = depth < BAND
    return {
        "u_rel_l2_all_frames": rel(u, u_ref),
        "u_rel_l2_worst_frame": max(rel(a, b) for a, b in zip(u, u_ref)),
        "vm_rel_l2_all_frames": rel(vm, vm_ref),
        "vm_rel_l2_worst_frame": max(rel(a, b) for a, b in zip(vm, vm_ref)),
        "vm_rel_l2_last_frame": rel(vm[-1], vm_ref[-1]),
        "vm_time_rms_rel_l2": rel(rms, rms_ref),
        "vm_time_rms_rel_l2_band": rel(rms[band], rms_ref[band]),
        "vm_time_rms_rel_l2_centre": rel(rms[~band], rms_ref[~band]),
        "vm_time_rms_band_mean_ratio": float(rms[band].mean() / rms_ref[band].mean()),
        "vm_time_rms_band_max_ratio": float((rms[band] / rms_ref[band]).max()),
        "vm_rel_l2_per_frame": [rel(a, b) for a, b in zip(vm, vm_ref)],
        "u_rel_l2_per_frame": [rel(a, b) for a, b in zip(u, u_ref)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validation/absorbing_run")
    ap.add_argument("--ref", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--poisson-max-iters", type=int, default=1000)
    ap.add_argument(
        "--extra", action="store_true", help="also sweep strength and profile at 20 voxels"
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = {f"clamped_{n}": (n, None) for n in (CORE, CORE + 20, CORE + 40, CORE + 60)}
    for thick in (10, 20, 30):
        n = CORE + 2 * thick
        cases[f"layer_{thick}"] = (n, {"thickness": thick})
        cases[f"layer_{thick}_stretch_only"] = (n, {"thickness": thick, "reflection": 1.0})
        cases[f"layer_{thick}_damping_only"] = (n, {"thickness": thick, "stretch": 1.0})
    if args.extra:
        for stretch in (2.0, 4.0, 8.0, 16.0):
            cases[f"layer_20_S{stretch:g}"] = (CORE + 40, {"thickness": 20, "stretch": stretch})
        for r in (0.5, 0.05, 1e-2, 1e-3):
            cases[f"layer_20_R{r:g}"] = (CORE + 40, {"thickness": 20, "reflection": r})
        for prof in ("linear", "cubic", "cosine"):
            cases[f"layer_20_{prof}"] = (CORE + 40, {"thickness": 20, "profile": prof})
        cases["layer_20_x_faces_only"] = (CORE + 40, {"thickness": 20, "faces": ["x-", "x+"]})
    cases[f"ref_clamped_{args.ref}"] = (args.ref, None)  # last, it is the long one

    info = {}
    for name, (n, absorbing) in cases.items():
        f = out / f"{name}.npz"
        if not f.exists():
            frames, wall, per_step = run(n, absorbing, args.threads, args.poisson_max_iters)
            np.savez(f, frames=frames, wall=wall, per_step=per_step, n=n)
            print(f"{name}: n={n} wall {wall:.1f} s, {per_step * 1e3:.1f} ms/step", flush=True)
        d = np.load(f)
        info[name] = {
            "n": int(d["n"]),
            "absorbing": absorbing,
            "wall_s": float(d["wall"]),
            "ms_per_step": float(d["per_step"]) * 1e3,
        }

    ref_name = f"ref_clamped_{args.ref}"
    ref_frames = np.load(out / f"{ref_name}.npz")["frames"]
    for name in cases:
        if name == ref_name:
            continue
        info[name].update(compare(np.load(out / f"{name}.npz")["frames"], ref_frames))
        r = info[name]
        print(
            f"{name:26s} n={r['n']:4d}  u {r['u_rel_l2_all_frames']:.4f}  "
            f"vM {r['vm_rel_l2_all_frames']:.4f} (worst frame {r['vm_rel_l2_worst_frame']:.4f})  "
            f"vM time-RMS {r['vm_time_rms_rel_l2']:.4f} band {r['vm_time_rms_rel_l2_band']:.4f} "
            f"ratio {r['vm_time_rms_band_mean_ratio']:.3f}",
            flush=True,
        )
    params = {
        "rho": RHO,
        "mu": MU,
        "eta": ETA,
        "dx": DX,
        "dt": DT,
        "n_steps": N_STEPS,
        "push_steps": PUSH_STEPS,
        "core": CORE,
        "edge": EDGE,
        "band": BAND,
        "ax_mm": AX_MM,
        "lat_mm": LAT_MM,
        "threads": args.threads,
    }
    (out / "summary.json").write_text(json.dumps({"params": params, "runs": info}, indent=1))


if __name__ == "__main__":
    main()
