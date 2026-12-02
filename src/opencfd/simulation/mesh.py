"""Unstructured triangular meshes of a cylinder in a channel, built with gmsh (OCC kernel).

Mesh density is controlled by three target sizes (all in metres):

* ``h_obstacle``: on the cylinder surface (boundary layer, forces).
* ``h_wake``: in a box covering the cylinder and its near wake (recirculation, shedding).
* ``h_far``: everywhere else.

``MeshSizes.for_level(geometry, level)`` gives a family with a constant refinement ratio
of 2 between levels, which is what a mesh-convergence study needs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any

import gmsh

from opencfd.geometry.shapes import CylinderInChannel


class Marker(IntEnum):
    """Physical-group tags shared by the mesher and the solvers."""

    FLUID = 1
    INLET = 2
    OUTLET = 3
    WALLS = 4
    OBSTACLE = 5


@dataclass(frozen=True, slots=True)
class MeshSizes:
    h_obstacle: float
    h_wake: float
    h_far: float
    wake_length: float = 1.0
    """Downstream extent (m) of the wake refinement box, measured from the cylinder centre."""
    wake_half_height: float = 0.1
    """Half-height (m) of the wake refinement box, centred on the cylinder."""

    def scaled(self, factor: float) -> MeshSizes:
        """All target sizes multiplied by ``factor`` (box extents unchanged)."""
        return replace(
            self,
            h_obstacle=self.h_obstacle * factor,
            h_wake=self.h_wake * factor,
            h_far=self.h_far * factor,
        )

    @classmethod
    def for_level(cls, geometry: CylinderInChannel, level: int) -> MeshSizes:
        """Mesh family for convergence studies; each level halves every size.

        Level 0 puts ~32 elements around the cylinder; level ``k`` puts ``32 * 2**k``.
        """
        if level < 0:
            raise ValueError(f"level must be >= 0, got {level}")
        d = geometry.cylinder.diameter
        base = cls(
            h_obstacle=3.141592653589793 * d / 32,
            h_wake=d / 5,
            h_far=d / 2,
            wake_length=min(10 * d, geometry.channel.length - geometry.cylinder.cx),
            wake_half_height=min(1.5 * d, 0.5 * geometry.channel.height),
        )
        return base.scaled(0.5**level)


def build_gmsh_model(
    geometry: CylinderInChannel,
    sizes: MeshSizes,
    *,
    geometric_order: int = 2,
    model_name: str = "cylinder_channel",
) -> Any:
    """Build and mesh the 2D fluid domain in the current gmsh session.

    The caller owns the gmsh session (``gmsh.initialize()`` / ``gmsh.finalize()``).
    Returns ``gmsh.model`` for convenience. With ``geometric_order=2`` the elements are
    quadratic, so the cylinder boundary is curved rather than a polygon; this matters for
    force accuracy with P2 velocity.
    """
    ch, cyl = geometry.channel, geometry.cylinder
    gmsh.option.setNumber("General.Verbosity", 2)  # warnings and errors only
    gmsh.model.add(model_name)
    occ = gmsh.model.occ

    rect = occ.addRectangle(0.0, 0.0, 0.0, ch.length, ch.height)
    disk = occ.addDisk(cyl.cx, cyl.cy, 0.0, cyl.radius, cyl.radius)
    fluid, _ = occ.cut([(2, rect)], [(2, disk)])
    occ.synchronize()

    surfaces = [tag for dim, tag in fluid if dim == 2]
    if len(surfaces) != 1:
        raise RuntimeError(f"expected one fluid surface after boolean cut, got {surfaces}")
    gmsh.model.addPhysicalGroup(2, surfaces, Marker.FLUID, name="fluid")

    tol = 1e-6 * max(ch.length, ch.height)
    groups: dict[Marker, list[int]] = {m: [] for m in Marker if m is not Marker.FLUID}
    for _, curve in gmsh.model.getBoundary([(2, surfaces[0])], oriented=False):
        x, y, _ = occ.getCenterOfMass(1, curve)
        if abs(x) < tol:
            groups[Marker.INLET].append(curve)
        elif abs(x - ch.length) < tol:
            groups[Marker.OUTLET].append(curve)
        elif abs(y) < tol or abs(y - ch.height) < tol:
            groups[Marker.WALLS].append(curve)
        else:
            groups[Marker.OBSTACLE].append(curve)
    for marker, curves in groups.items():
        if not curves:
            raise RuntimeError(f"no boundary curves classified as {marker.name}")
        gmsh.model.addPhysicalGroup(1, curves, marker, name=marker.name.lower())

    # --- size fields: refined near the obstacle and in the wake box, coarse elsewhere.
    field = gmsh.model.mesh.field
    dist = field.add("Distance")
    field.setNumbers(dist, "CurvesList", groups[Marker.OBSTACLE])
    field.setNumber(dist, "Sampling", 400)

    near = field.add("Threshold")
    field.setNumber(near, "InField", dist)
    field.setNumber(near, "SizeMin", sizes.h_obstacle)
    field.setNumber(near, "SizeMax", sizes.h_far)
    field.setNumber(near, "DistMin", 0.25 * cyl.radius)
    field.setNumber(near, "DistMax", 4.0 * cyl.diameter)

    wake = field.add("Box")
    field.setNumber(wake, "VIn", sizes.h_wake)
    field.setNumber(wake, "VOut", sizes.h_far)
    field.setNumber(wake, "XMin", cyl.cx - cyl.diameter)
    field.setNumber(wake, "XMax", cyl.cx + sizes.wake_length)
    field.setNumber(wake, "YMin", max(0.0, cyl.cy - sizes.wake_half_height))
    field.setNumber(wake, "YMax", min(ch.height, cyl.cy + sizes.wake_half_height))
    field.setNumber(wake, "Thickness", 2.0 * cyl.diameter)

    combined = field.add("Min")
    field.setNumbers(combined, "FieldsList", [near, wake])
    field.setAsBackgroundMesh(combined)

    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay

    gmsh.model.mesh.generate(2)
    if geometric_order > 1:
        gmsh.model.mesh.setOrder(geometric_order)
    return gmsh.model
