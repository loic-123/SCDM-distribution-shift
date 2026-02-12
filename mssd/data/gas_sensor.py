"""UCI Gas Sensor Array Drift dataset loader.

13,910 measurements from 16 chemical sensors over 36 months.
Contains documented sensor drift (batch effect).
10 batches representing different time periods.

Download from: https://archive.ics.uci.edu/ml/datasets/Gas+Sensor+Array+Drift+Dataset
"""

import numpy as np
from pathlib import Path


def load_gas_sensor_drift(data_path: str = None) -> dict:
    """Load UCI Gas Sensor Array Drift dataset.

    The dataset consists of 10 batch files (batch1.dat to batch10.dat).
    Each line has format: class_label feat_id:value feat_id:value ...

    Parameters
    ----------
    data_path : str or None
        Path to the directory containing batch*.dat files.
        If None, looks in ./data/gas_sensor/.

    Returns
    -------
    data_by_batch : dict
        Keys = batch_ids (1-10), values = np.ndarray of features.
    """
    if data_path is None:
        data_path = Path(__file__).parent.parent.parent / "data" / "gas_sensor"
    else:
        data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Gas Sensor data not found at {data_path}. "
            "Download from: https://archive.ics.uci.edu/ml/datasets/"
            "Gas+Sensor+Array+Drift+Dataset and extract batch*.dat files."
        )

    data_by_batch = {}
    for batch_id in range(1, 11):
        batch_file = data_path / f"batch{batch_id}.dat"
        if not batch_file.exists():
            print(f"Warning: {batch_file} not found, skipping batch {batch_id}")
            continue

        features_list = []
        with open(batch_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                # First element is class:label, rest are feat_id:value
                feat_dict = {}
                for part in parts[1:]:
                    feat_id, value = part.split(':')
                    feat_dict[int(feat_id)] = float(value)

                # Convert to array (features are 1-indexed up to 128)
                n_feats = max(feat_dict.keys()) if feat_dict else 128
                feat_array = np.zeros(n_feats)
                for fid, val in feat_dict.items():
                    feat_array[fid - 1] = val
                features_list.append(feat_array)

        if features_list:
            # Ensure all arrays same length
            max_len = max(len(f) for f in features_list)
            padded = []
            for f in features_list:
                if len(f) < max_len:
                    f = np.pad(f, (0, max_len - len(f)))
                padded.append(f)

            data_by_batch[batch_id] = np.array(padded)

    return data_by_batch


def prepare_gas_sensor_stream(data_by_batch: dict,
                              ref_batch: int = 1) -> tuple:
    """Prepare reference and streaming data from Gas Sensor dataset.

    Parameters
    ----------
    data_by_batch : dict
        Output of load_gas_sensor_drift().
    ref_batch : int
        Batch to use as reference. Default: 1.

    Returns
    -------
    x_ref : np.ndarray
        Reference features.
    x_stream : np.ndarray
        Concatenated stream features from subsequent batches.
    batch_boundaries : list of int
        Sample indices where each new batch begins.
    """
    x_ref = data_by_batch[ref_batch]

    stream_batches = sorted([b for b in data_by_batch.keys() if b != ref_batch])
    stream_parts = []
    boundaries = [0]

    for batch_id in stream_batches:
        features = data_by_batch[batch_id]
        stream_parts.append(features)
        boundaries.append(boundaries[-1] + len(features))

    x_stream = np.concatenate(stream_parts, axis=0)

    return x_ref, x_stream, boundaries
