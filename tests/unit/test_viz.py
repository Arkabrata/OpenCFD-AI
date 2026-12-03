from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from opencfd.geometry import DFG_GEOMETRY, CartesianGrid  # noqa: E402
from opencfd.viz import plot_case  # noqa: E402


def test_plot_case_draws_six_panels() -> None:
    grid = CartesianGrid(DFG_GEOMETRY.channel, 110, 21)
    xx, yy = grid.meshgrid()
    mask = DFG_GEOMETRY.fluid_mask(xx, yy).astype(np.uint8)
    h = grid.channel.height
    u = 6.0 * yy * (h - yy) / h**2 * mask
    fields = np.stack([u, np.zeros_like(u), -xx * mask])
    fig = plot_case(fields, mask, grid, title="Poiseuille")
    try:
        # 6 field panels + 6 colour bars.
        assert len(fig.axes) == 12
    finally:
        matplotlib.pyplot.close(fig)
