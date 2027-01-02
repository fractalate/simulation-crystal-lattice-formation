from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def read_points(file_name : str | Path):
    table = pq.read_table(file_name)

    atom_positions = np.column_stack([
        table["x"].to_numpy(),
        table["y"].to_numpy(),
        table["z"].to_numpy(),
    ])

    return atom_positions
