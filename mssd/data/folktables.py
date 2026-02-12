"""Folktables / ACS Income data loader.

Loads the American Community Survey (ACS) data for income prediction.
The temporal shift between survey years is natural and documented.
"""

import numpy as np


def load_folktables_income(states: list = None,
                           years: list = None,
                           download: bool = True) -> dict:
    """Load ACS Income prediction task data.

    Returns dict with keys = years, values = dict with 'features' and 'labels'.

    The temporal shift between years is natural and documented.
    Use year 2014 as reference, subsequent years as streaming data.

    Parameters
    ----------
    states : list of str
        US states to load. Default: ['CA'].
    years : list of int
        Survey years. Default: [2014, 2015, 2016, 2017, 2018].
    download : bool
        Whether to download data if not cached. Default: True.

    Returns
    -------
    data_by_year : dict
        Keys = years, values = {'features': np.ndarray, 'labels': np.ndarray}

    Requires
    --------
    pip install folktables
    """
    try:
        from folktables import ACSDataSource, ACSIncome
    except ImportError:
        raise ImportError(
            "folktables is required for this loader. "
            "Install with: pip install folktables"
        )

    if states is None:
        states = ['CA']
    if years is None:
        years = [2014, 2015, 2016, 2017, 2018]

    data_by_year = {}
    for year in years:
        source = ACSDataSource(
            survey_year=year, horizon='1-Year', survey='person'
        )
        acs_data = source.get_data(states=states, download=download)
        features, labels, _ = ACSIncome.df_to_numpy(acs_data)
        data_by_year[year] = {
            'features': features.astype(np.float64),
            'labels': labels.astype(np.float64),
        }

    return data_by_year


def prepare_folktables_stream(data_by_year: dict,
                              ref_year: int = 2014) -> tuple:
    """Prepare reference and streaming data from Folktables.

    Parameters
    ----------
    data_by_year : dict
        Output of load_folktables_income().
    ref_year : int
        Year to use as reference. Default: 2014.

    Returns
    -------
    x_ref : np.ndarray
        Reference features.
    x_stream : np.ndarray
        Concatenated stream features from subsequent years.
    year_boundaries : list of int
        Sample indices where each new year begins in x_stream.
    """
    x_ref = data_by_year[ref_year]['features']

    stream_years = sorted([y for y in data_by_year.keys() if y != ref_year])
    stream_parts = []
    boundaries = [0]

    for year in stream_years:
        features = data_by_year[year]['features']
        stream_parts.append(features)
        boundaries.append(boundaries[-1] + len(features))

    x_stream = np.concatenate(stream_parts, axis=0)

    return x_ref, x_stream, boundaries
