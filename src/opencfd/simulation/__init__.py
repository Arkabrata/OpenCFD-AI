"""Conventional CFD (FEniCSx + gmsh) used to generate ground truth.

This subpackage is only importable inside the simulation environment
(``environment-sim.yml``). The rest of ``opencfd`` never imports it (ADR-0009), so this
``__init__`` deliberately re-exports nothing that would pull in dolfinx or gmsh.
"""
