"""Figures for the absorbing-layer validation (reads the runs of validate_absorbing.py)."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import validate_absorbing as V  # noqa: N812

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="validation/absorbing_run")
args = ap.parse_args()
out = Path(args.out)
runs = json.loads((out / "summary.json").read_text())["runs"]
ref = np.load(out / "ref_clamped_300.npz")["frames"]
t_ms = (np.arange(ref.shape[0]) + 1) * V.FRAME_EVERY * V.DT * 1e3
C = {"clamped": "#555555", "damping": "#d95f02", "stretch": "#7570b3", "layer": "#1b9e77"}

# ---- figure 1: error against box size, and against time
fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.2))
sizes = [60, 80, 100, 120]
a0.semilogy(
    sizes,
    [100 * runs[f"clamped_{n}"]["vm_rel_l2_all_frames"] for n in sizes],
    "o-",
    color=C["clamped"],
    label="clamped walls, no layer",
)
for key, lab, col in (
    ("_damping_only", "damping only (stretch 1)", C["damping"]),
    ("_stretch_only", "stretching only", C["stretch"]),
    ("", "default layer (stretch 6 + damping)", C["layer"]),
):
    a0.semilogy(
        [80, 100, 120],
        [100 * runs[f"layer_{t}{key}"]["vm_rel_l2_all_frames"] for t in (10, 20, 30)],
        "o-",
        color=col,
        label=lab,
    )
for n, t in ((80, 10), (100, 20), (120, 30)):
    a0.annotate(
        f"{t} voxels",
        (n, 100 * runs[f"layer_{t}"]["vm_rel_l2_all_frames"]),
        textcoords="offset points",
        xytext=(0, -14),
        ha="center",
        fontsize=8,
        color=C["layer"],
    )
a0.set_xticks(sizes, [f"{n}\n({n * 0.3:.0f} mm)" for n in sizes])
a0.set_xlabel("box size (voxels); the compared interior is the central 60 voxels (18 mm)")
a0.set_ylabel("von Mises strain error vs 300-voxel box (%)")
a0.set_title("Error over all frames")
a0.grid(True, which="both", alpha=0.3)
a0.legend(fontsize=8)
for name, lab, col, ls in (
    ("clamped_80", "clamped, 80", C["clamped"], "--"),
    ("clamped_100", "clamped, 100", C["clamped"], "-"),
    ("layer_20_damping_only", "damping only, 100", C["damping"], "-"),
    ("layer_10", "default layer 10, box 80", C["layer"], "--"),
    ("layer_20", "default layer 20, box 100", C["layer"], "-"),
):
    a1.semilogy(t_ms, 100 * np.array(runs[name]["vm_rel_l2_per_frame"]), ls, color=col, label=lab)
a1.axvline(V.PUSH_STEPS * V.DT * 1e3, color="k", lw=0.6, ls=":")
a1.text(V.PUSH_STEPS * V.DT * 1e3, a1.get_ylim()[0] * 1.3, " push ends", fontsize=8)
a1.set_xlabel("time (ms)")
a1.set_ylabel("von Mises strain error (%)")
a1.set_title("Error per frame")
a1.grid(True, which="both", alpha=0.3)
a1.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "fig_absorbing_error.png", dpi=150)

# ---- figure 2: maps of the time-RMS von Mises strain in the plane through the push axis
E = V.EDGE
inner = (slice(None),) + (slice(E, V.CORE - E),) * 3


def rms(name):
    vm = V.von_mises(np.load(out / f"{name}.npz")["frames"])[inner]
    return np.sqrt((vm**2).mean(0))[:, :, (V.CORE - 2 * E) // 2]


r_ref = rms("ref_clamped_300")
names = [
    ("clamped_80", "clamped, box 80"),
    ("layer_10_damping_only", "damping only 10, box 80"),
    ("layer_10", "default layer 10, box 80"),
    ("clamped_100", "clamped, box 100"),
    ("layer_20_damping_only", "damping only 20, box 100"),
    ("layer_20", "default layer 20, box 100"),
]
ext = [-(V.CORE / 2 - E) * 0.3, (V.CORE / 2 - E) * 0.3] * 2
fig, axs = plt.subplots(2, 4, figsize=(14, 6.6))
im0 = axs[0, 0].imshow(r_ref * 1e6, extent=ext, cmap="magma", origin="upper")
axs[0, 0].set_title("reference (300-voxel box)\ntime-RMS von Mises strain", fontsize=9)
fig.colorbar(im0, ax=axs[0, 0], label="microstrain", shrink=0.8)
axs[1, 0].axis("off")
axs[1, 0].text(
    -0.15,
    0.5,
    "Other panels: difference\nfrom the reference, in %\nof the reference peak.\n"
    "Same colour scale in all six.\n\nDepth is the push axis.\n"
    "Top row: 80-voxel boxes.\nBottom row: 100-voxel boxes.",
    fontsize=9,
    va="center",
)
lim = 3.0
for k, (name, lab) in enumerate(names):
    ax = axs[k // 3, 1 + k % 3]
    d = 100 * (rms(name) - r_ref) / r_ref.max()
    im = ax.imshow(d, extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="upper")
    ax.set_title(f"{lab}\nmax |diff| {np.abs(d).max():.2f}% of peak", fontsize=9)
fig.colorbar(im, ax=axs[:, 1:], label="difference (% of reference peak)", shrink=0.8)
for ax in axs.ravel()[[0, 1, 2, 3, 5, 6, 7]]:
    ax.set_xlabel("lateral (mm)", fontsize=8)
for ax in (axs[0, 0], axs[1, 1]):
    ax.set_ylabel("depth (mm)", fontsize=8)
fig.savefig(out / "fig_absorbing_maps.png", dpi=150, bbox_inches="tight")

# ---- figure 3: displacement trace at the rim of the interior
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
m = V.CORE // 2
for ax, (idx, where) in zip(
    axs, (((m, m, m), "centre of the push"), ((m, m + 24, m), "7.2 mm lateral of the centre"))
):
    ax.plot(
        t_ms, ref[(slice(None), *idx, 0)] * 1e6, "k-", lw=2.5, label="reference (300-voxel box)"
    )
    for name, lab, col, ls in (
        ("clamped_80", "clamped, box 80", C["clamped"], "--"),
        ("layer_10_damping_only", "damping only 10, box 80", C["damping"], "--"),
        ("layer_10", "default layer 10, box 80", C["layer"], "-"),
    ):
        ax.plot(
            t_ms,
            np.load(out / f"{name}.npz")["frames"][(slice(None), *idx, 0)] * 1e6,
            ls,
            color=col,
            label=lab,
        )
    ax.set_title(f"Axial displacement, {where}", fontsize=10)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("u_x (µm)")
    ax.grid(True, alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "fig_absorbing_traces.png", dpi=150)
print("saved figures in", out)
