import astroid
import logging
import pandas as pd

from collections.abc import Mapping, Callable
from pathlib import Path

from dille.checkers.sampling.rapid_csv_sampler import RapidCsvSampler
from dille.config import ConfigKeys, get_setting

logger = logging.Logger(__name__)


def pandas_read_csv(call_node: astroid.Call) -> pd.DataFrame:
    arg_options = ["filepath_or_buffer"]
    args = [arg.value for arg in call_node.args]
    kwargs = {kw.arg: kw.value.value for kw in call_node.keywords}

    filepath = kwargs[arg_options[0]] if len(args) == 0 else args[0]
    filepath = Path(filepath)

    rapid_csv = RapidCsvSampler(filepath, with_header=True)
    sample_size = get_setting(ConfigKeys.SampleSize)
    sample = rapid_csv.sample_csv(sample_size)
    sample = list(sample)
    header = sample[0]  # next(sample)
    df = pd.DataFrame(sample[1:], columns=header)

    if len(df) != sample_size:
        logger.warning(f"Requested sample size ({sample_size}) and received sample size ({len(df)}) is different.")

    return df


SUPPORTED_RAPID_CSV: Mapping[str, Callable[[astroid.Call], pd.DataFrame]] = {"pandas.read_csv": pandas_read_csv}
