#!/usr/bin/env bash
set -e
python -m pytest
python -m exp.exp1_running_example
python -m exp.exp2_fundamental_matrix
python -m exp.exp3_manifold_geometry
python -m exp.exp4_cartan_tensor
