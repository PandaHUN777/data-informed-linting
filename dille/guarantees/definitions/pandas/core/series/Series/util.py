"""Helpers shared by the guarantees of the `pandas.Series` constructor and its methods."""

SERIES_ENDPOINTS = ("pandas.Series", "pandas.core.series.Series")


def get_series_method_endpoints(*, method: str) -> tuple[str, ...]:
    """Returns the endpoints of a Series method, for every name of the Series class."""
    endpoints = tuple(f"{api}.{method}" for api in SERIES_ENDPOINTS)
    return endpoints
