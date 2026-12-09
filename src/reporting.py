"""Writers for aggregate result tables (JSON metrics, CSV tables) under the results directory."""
import json
import os

import numpy as np
import pandas as pd

from src import config


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def write_json(name: str, payload: dict) -> str:
    """Write payload as results/<name>.json (aggregate metrics only) and return the path."""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    path = os.path.join(config.RESULTS_DIR, f"{name}.json")
    with open(path, "w") as fh:
        json.dump(_jsonable(payload), fh, indent=2)
    return path


def write_table(name: str, table: pd.DataFrame) -> str:
    """Write a table as results/<name>.csv and return the path."""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    path = os.path.join(config.RESULTS_DIR, f"{name}.csv")
    table.to_csv(path, index=False, float_format="%.6f")
    return path
