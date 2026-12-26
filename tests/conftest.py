import numpy as np
import pytest


@pytest.fixture
def network_file(tmp_path):
    """Networks that have learned nothing, in the file that a training writes."""
    layers = [2112, 512, 64, 64]
    weights = 6 * sum((a + 1) * b for a, b in zip(layers, layers[1:]))
    numbers = np.random.default_rng(0).normal(0, 0.1, weights).astype("<f2")
    parts = [np.array(layers, "<u4"), np.zeros(32, "<f4"), numbers]
    file = tmp_path / "network.trix"
    file.write_bytes(b"trixnet1" + b"".join(part.tobytes() for part in parts))
    return file
