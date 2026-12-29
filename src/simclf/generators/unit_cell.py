import numpy as np

from simclf.typing import Point3D, Point3DArray


def generate_sc_cells(
    length: int,
    width: int,
    height: int,
    lattice_parameter: float | None = None,
    lattice_normal_x: Point3D | None = None,
    lattice_normal_y: Point3D | None = None,
    lattice_normal_z: Point3D | None = None,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
) -> Point3DArray:
    has_any_lattice_normals = (
        lattice_normal_x is not None
        or lattice_normal_x is not None
        or lattice_normal_x is not None
    )

    has_lattice_normals = (
        lattice_normal_x is not None
        and lattice_normal_x is not None
        and lattice_normal_x is not None
    )

    has_lattice_parameter = lattice_parameter is not None

    if has_lattice_parameter == has_any_lattice_normals:
        raise ValueError("lattice_parameter and lattice_normal_x/y/z are mutually exclusive")

    if has_lattice_parameter:
        lattice_normal_x = np.array([lattice_parameter, 0, 0])
        lattice_normal_y = np.array([0, lattice_parameter, 0])
        lattice_normal_z = np.array([0, 0, lattice_parameter])
    elif not has_lattice_normals:
        raise ValueError("lattice_normal_x/y/z are all required")
    
    assert lattice_normal_x is not None
    assert lattice_normal_y is not None
    assert lattice_normal_z is not None

    atom_positions = []

    p = np.array([x, y, z])

    for ix in range(length + 1):
        for iy in range(width + 1):
            for iz in range(height + 1):
                atom_positions.append(
                    p
                    + ix * lattice_normal_x
                    + iy * lattice_normal_y
                    + iz * lattice_normal_z
                )

    return np.array(atom_positions)


# TODO: needs some testing
def generate_bcc_cells(
    length: int,
    width: int,
    height: int,
    lattice_parameter: float | None = None,
    lattice_normal_x: Point3D | None = None,
    lattice_normal_y: Point3D | None = None,
    lattice_normal_z: Point3D | None = None,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
) -> Point3DArray:
    has_any_lattice_normals = (
        lattice_normal_x is not None
        or lattice_normal_x is not None
        or lattice_normal_x is not None
    )

    has_lattice_normals = (
        lattice_normal_x is not None
        and lattice_normal_x is not None
        and lattice_normal_x is not None
    )

    has_lattice_parameter = lattice_parameter is not None

    if has_lattice_parameter == has_any_lattice_normals:
        raise ValueError("lattice_parameter and lattice_normal_x/y/z are mutually exclusive")

    if has_lattice_parameter:
        lattice_normal_x = np.array([lattice_parameter, 0, 0])
        lattice_normal_y = np.array([0, lattice_parameter, 0])
        lattice_normal_z = np.array([0, 0, lattice_parameter])
    elif not has_lattice_normals:
        raise ValueError("lattice_normal_x/y/z are all required")
    
    assert lattice_normal_x is not None
    assert lattice_normal_y is not None
    assert lattice_normal_z is not None

    atom_positions = []

    p = np.array([x, y, z])

    for ix in range(length + 1):
        for iy in range(width + 1):
            for iz in range(height + 1):
                atom_positions.append(
                    p
                    + ix * lattice_normal_x
                    + iy * lattice_normal_y
                    + iz * lattice_normal_z
                )

        if ix > 0:
            for iy in range(width):
                for iz in range(height):
                    atom_positions.append(
                        p
                        + ix * lattice_normal_x - lattice_normal_x / 2
                        + iy * lattice_normal_y + lattice_normal_y / 2
                        + iz * lattice_normal_z + lattice_normal_z / 2
                    )

    return np.array(atom_positions)
