"""Contour, vorticity and streamline plots of one gridded case.

Solid cells are masked out (pressure there is undefined), and vorticity is computed from
the velocity with the same finite differences as everywhere else (ADR-0008).
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from opencfd.geometry.grid import CartesianGrid
from opencfd.physics.derived import speed, vorticity


def plot_case(
    fields: np.ndarray[Any, Any],
    mask: np.ndarray[Any, Any],
    grid: CartesianGrid,
    *,
    title: str = "",
    streamline_density: float = 1.6,
) -> Figure:
    """Six stacked panels: u, v, p, |u|, vorticity and streamlines.

    ``fields`` is ``(3, ny, nx)`` non-dimensional ``u, v, p``; ``mask`` is 1 in the fluid.
    Vorticity is in units of Ū/m (non-dimensional velocity, dimensional length).
    """
    u, v, p = (np.asarray(f, dtype=np.float64) for f in fields)
    solid = np.asarray(mask) == 0
    omega = vorticity(u, v, grid.dx, grid.dy)
    # Gradients are unreliable on the staircase wall, so hide two fluid layers around it.
    near_wall = solid.copy()
    for _ in range(2):
        grown = near_wall.copy()
        for axis in (0, 1):
            for shift in (-1, 1):
                grown |= np.roll(near_wall, shift, axis=axis)
        near_wall = grown
    omega_lim = float(np.percentile(np.abs(omega[~near_wall]), 99))

    panels: list[tuple[str, np.ndarray[Any, Any], str, tuple[float, float] | None]] = [
        ("u / Ū", u, "RdBu_r", None),
        ("v / Ū", v, "RdBu_r", None),
        ("p / (ρ Ū²)", p, "viridis", None),
        ("|u| / Ū", speed(u, v), "magma", None),
        ("vorticity ω (Ū/m)", omega, "RdBu_r", (-omega_lim, omega_lim)),
    ]
    extent = (0.0, grid.channel.length, 0.0, grid.channel.height)
    fig, axes = plt.subplots(len(panels) + 1, 1, figsize=(10, 10.5), constrained_layout=True)
    for ax, (label, data, cmap, limits) in zip(axes, panels, strict=False):
        hide = near_wall if label.startswith("vorticity") else solid
        masked = np.ma.masked_where(hide, data)
        if limits is None and cmap == "RdBu_r":
            lim = float(np.max(np.abs(masked)))
            limits = (-lim, lim)
        image = ax.imshow(
            masked,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmin=None if limits is None else limits[0],
            vmax=None if limits is None else limits[1],
            interpolation="nearest",
        )
        ax.set_ylabel("y (m)")
        fig.colorbar(image, ax=ax, label=label, shrink=0.9, pad=0.01)

    ax = axes[-1]
    xx, yy = grid.meshgrid()
    stream = ax.streamplot(
        xx,
        yy,
        np.where(solid, np.nan, u),
        np.where(solid, np.nan, v),
        density=streamline_density,
        linewidth=0.6,
        color=speed(u, v),
        cmap="magma",
        arrowsize=0.6,
    )
    fig.colorbar(stream.lines, ax=ax, label="|u| / Ū", shrink=0.9, pad=0.01)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_ylabel("y (m)")
    ax.set_xlabel("x (m)")
    ax.set_title("streamlines", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig
