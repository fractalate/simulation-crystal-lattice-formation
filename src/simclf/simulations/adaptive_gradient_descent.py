import json
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import logging

from simclf.algorithm.gradient import calculate_gradient, index_tensor_excluding
from simclf.generators.uniform_points_3d import generate_uniform_points_3d
from simclf.physics.atom import calculate_equilibrium_spacing
from simclf.physics.energy import calculate_potential_energy_of_basic_system
from simclf.typing import Point3DArray


class SimulationAdaptiveGradientDescent():
    VERSION = "1.1"

    def __init__(
        self,
        attractive_factor: float,
        repulsive_factor: float,
        repulsive_power: float,
        atom_positions: Point3DArray,
        gradient: Point3DArray,
    ):
        self.attractive_factor: float = attractive_factor
        self.repulsive_factor: float = repulsive_factor
        self.repulsive_power: float = repulsive_power
        self.atom_positions: Point3DArray = atom_positions
        self.gradient: Point3DArray = gradient
        self.potential_energy_of_system: float = calculate_potential_energy_of_basic_system(
            atom_positions=self.atom_positions,
            attractive_factor=self.attractive_factor,
            repulsive_factor=self.repulsive_factor,
            repulsive_power=self.repulsive_power,
        )

    def save_state(self, file_name: str | Path):
        parameters = {
            "version": SimulationAdaptiveGradientDescent.VERSION,
            "attractive_factor": self.attractive_factor,
            "repulsive_factor": self.repulsive_factor,
            "repulsive_power": self.repulsive_power,
        }

        state_schema = pa.schema([
            ("x", pa.float64()),
            ("y", pa.float64()),
            ("z", pa.float64()),
            ("gradient_x", pa.float64()),
            ("gradient_y", pa.float64()),
            ("gradient_z", pa.float64()),
        ]).with_metadata({
            b"parameters": json.dumps(parameters).encode(),
        })

        with pq.ParquetWriter(file_name, state_schema) as writer:
            table = pa.table({
                "x": self.atom_positions[:, 0],
                "y": self.atom_positions[:, 1],
                "z": self.atom_positions[:, 2],
                "gradient_x": self.gradient[:, 0],
                "gradient_y": self.gradient[:, 1],
                "gradient_z": self.gradient[:, 2],
            }, schema=state_schema)
            writer.write_table(table)

    @staticmethod
    def load_state(file_name: str | Path):
        table = pq.read_table(file_name)

        metadata = table.schema.metadata
        parameters = json.loads(metadata[b"parameters"])

        atom_positions = np.column_stack([
            table["x"].to_numpy(),
            table["y"].to_numpy(),
            table["z"].to_numpy(),
        ])

        gradient = np.column_stack([
            table["gradient_x"].to_numpy(),
            table["gradient_y"].to_numpy(),
            table["gradient_z"].to_numpy(),
        ])

        return {
            **parameters,
            "atom_positions": atom_positions,
            "gradient": gradient,
        }

    def get_potential_energy_of_system(self):
        return self.potential_energy_of_system

    def march(self, gradient: Point3DArray, step_size: float):
        scale_factor = np.linalg.norm(gradient.flatten())

        if scale_factor > 0.0:
            perturbation = - self.gradient / scale_factor * step_size

            attempt = 0
            reductions = 0
            while True:
                # March ahead while there are gains.
                attempt += 1
                atom_positions_next = self.atom_positions + perturbation
                potential_energy_of_system_next = calculate_potential_energy_of_basic_system(
                    atom_positions=atom_positions_next,
                    attractive_factor=self.attractive_factor,
                    repulsive_factor=self.repulsive_factor,
                    repulsive_power=self.repulsive_power,
                )

                if potential_energy_of_system_next < self.potential_energy_of_system:
                    self.atom_positions = atom_positions_next
                    self.potential_energy_of_system = potential_energy_of_system_next
                elif reductions < 10:
                    perturbation /= 2.0
                    reductions += 1
                    attempt -= 1
                elif attempt <= 1:
                    break
                else:
                    break

    def step(self, step_size: float):
        def objective_function(atom_positions):
            return calculate_potential_energy_of_basic_system(
                atom_positions=atom_positions,
                attractive_factor=self.attractive_factor,
                repulsive_factor=self.repulsive_factor,
                repulsive_power=self.repulsive_power,
            )
        self.gradient = calculate_gradient(
            self.atom_positions,
            objective_function,
            step_size,
            gradient=self.gradient,
        )

        gradient_magnitudes = np.linalg.norm(self.gradient, axis=1)
        std = np.std(gradient_magnitudes)

        # Find the gradient for atoms with a lot of potential.
        # We'll march then until they settle down.
        temp_gradient = self.gradient.copy()
        for i in range(self.atom_positions.shape[0]):
            if gradient_magnitudes[i] < std * 1.75:
                temp_gradient[i] = (0.0, 0.0, 0.0)
        self.march(temp_gradient, step_size)

        # Find the gradient for atoms with less potential.
        # We'll march then until they settle down.
        temp_gradient = self.gradient.copy()
        for i in range(self.atom_positions.shape[0]):
            if gradient_magnitudes[i] >= std * 1.75:
                temp_gradient[i] = (0.0, 0.0, 0.0)
        self.march(temp_gradient, step_size)


def save_config(
    file_name: str | Path,
    equilibrium_spacing: float,
    number_of_atoms: int,
    number_of_steps: int,
    simulation_dimension: float,
    step_size: float,
    simulation_dimension_scaler: float,
):
    parameters = {
        "equilibrium_spacing": equilibrium_spacing,
        "number_of_atoms": number_of_atoms,
        "number_of_steps": number_of_steps,
        "simulation_dimension": simulation_dimension,
        "step_size": step_size,
    }

    config_schema = pa.schema([
    ]).with_metadata({
        b"parameters": json.dumps(parameters).encode(),
    })

    with pq.ParquetWriter(file_name, config_schema) as writer:
        table = pa.table({
        }, schema=config_schema)
        writer.write_table(table)


def save_step(
    file_name: str | Path,
    atom_positions: Point3DArray,
    potential_energy_of_system: float,
    **kwargs,
):
    parameters = {
        **kwargs,
        "potential_energy_of_system": potential_energy_of_system,
    }

    state_schema = pa.schema([
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("z", pa.float64()),
    ]).with_metadata({
        b"parameters": json.dumps(parameters).encode(),
    })

    with pq.ParquetWriter(file_name, state_schema) as writer:
        table = pa.table({
            "x": atom_positions[:, 0],
            "y": atom_positions[:, 1],
            "z": atom_positions[:, 2],
        }, schema=state_schema)
        writer.write_table(table)


def setup_and_run_simulation(
    number_of_atoms: int = 20,
    number_of_steps: int = 100,
    simulation_dimension_scaler: float = 0.5,
):
    if number_of_atoms < 1:
        raise Exception(f"invalid {number_of_atoms=}. must be 1 or more.")

    if number_of_steps < 1:
        raise Exception(f"invalid {number_of_steps=}. must be 1 or more.")

    attractive_factor = 3.6e-28
    repulsive_factor = 1.0e-95
    repulsive_power = 8.0

    equilibrium_spacing = calculate_equilibrium_spacing(
        attractive_factor=attractive_factor,
        repulsive_factor=repulsive_factor,
        repulsive_power=repulsive_power,
    )
    # We'll simulate in a cube, so we roughly cube root N atoms along each axis.
    # Scale it down so we're really packing things into the space.
    # The system should expand to reach equilibrium.
    simulation_dimension = number_of_atoms**(1/3) * (2 * equilibrium_spacing) * simulation_dimension_scaler
    step_size = equilibrium_spacing / 100.0

    atom_positions = generate_uniform_points_3d(
        np.array([-simulation_dimension / 2.0, -simulation_dimension / 2.0, -simulation_dimension / 2.0]),
        np.array([ simulation_dimension / 2.0,  simulation_dimension / 2.0,  simulation_dimension / 2.0]),
        number_of_atoms,
    )

    # XXX maybe it's a good idea to make sure the atoms are not too close to each other.

    simulation = SimulationAdaptiveGradientDescent(
        attractive_factor=attractive_factor,
        repulsive_factor=repulsive_factor,
        repulsive_power=repulsive_power,
        atom_positions=atom_positions,
        gradient=np.zeros_like(atom_positions)
    )

    simulation_stamp: str = time.strftime("%Y%m%d-%H%M%S")
    out_dir: Path = (
        Path("out") / Path(f"{simulation_stamp}_adaptive_gradient_descent_{SimulationAdaptiveGradientDescent.VERSION}")
    )

    if not out_dir.is_dir():
        out_dir.mkdir(parents=True)

    logger = logging.getLogger("adaptive_gradient_descent")
    logger.setLevel(logging.DEBUG)
    logger.propagate = True
    file_handler = logging.FileHandler(out_dir / "output.log")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(file_handler)

    logger.info(f"output will be written to {out_dir}")

    save_config(
        out_dir / "config.parquet",
        equilibrium_spacing=equilibrium_spacing,
        number_of_atoms=number_of_atoms,
        number_of_steps=number_of_steps,
        simulation_dimension=simulation_dimension,
        step_size=step_size,
        simulation_dimension_scaler=simulation_dimension_scaler,
    )

    simulation.save_state(out_dir / "state.parquet")

    potential_energy_of_system_before = simulation.get_potential_energy_of_system()

    save_step(
        out_dir / f"step_{0:05d}.parquet",
        atom_positions=simulation.atom_positions,
        potential_energy_of_system=potential_energy_of_system_before
    )

    for step_number in range(1, number_of_steps):
        logger.info(f"{step_number=}")
        simulation.step(step_size / ((step_number // 10) + 1))

        potential_energy_of_system_after = simulation.get_potential_energy_of_system()
        change_in_potential_energy = potential_energy_of_system_after - potential_energy_of_system_before
        potential_energy_of_system_before = potential_energy_of_system_after

        simulation.save_state(out_dir / "state.parquet")
        save_step(
            out_dir / f"step_{step_number:05d}.parquet",
            atom_positions=simulation.atom_positions,
            potential_energy_of_system=potential_energy_of_system_before,
            change_in_potential_energy=change_in_potential_energy,
        )

    logger.info(f"see output in {out_dir}")


if __name__ == "__main__":
    import argparse
    import sys

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(logging.DEBUG)
    stdout_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root.addHandler(stdout_handler)

    parser = argparse.ArgumentParser()

    parser.add_argument("--atoms", "--number_of_atoms", "--number-of-atoms", dest="number_of_atoms", type=int)
    parser.add_argument("--steps", "--number_of_steps", "--number-of-steps", dest="number_of_steps", type=int)
    # Controls how tightly the atoms are spaced when they are generated. >1 for more sparse. <1 for tighter.
    parser.add_argument("--simulation-dimension-scaler", "--simulation_dimension_scaler", dest="simulation_dimension_scaler", type=float)

    args = {}
    for k, v in vars(parser.parse_args()).items():
        if v is not None:
            args[k] = v

    setup_and_run_simulation(**args)
