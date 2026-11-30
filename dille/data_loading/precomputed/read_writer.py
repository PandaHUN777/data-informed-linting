import json
import pickle
from pathlib import Path
from typing import Any

from dille.util.serialization.pandas_and_numpy_type_encoder import PandasAndNumpyTypeEncoder


class PrecomputeReadWriter:
    def read(self, path: str | Path) -> dict: ...

    def write(self, path: str | Path, data: dict): ...


class JsonPrecomputeReadWriter(PrecomputeReadWriter):
    def read(self, path: str | Path) -> dict:
        with open(path, "r") as local_prec_file:
            data = _decode_tuple_keys(json.loads(local_prec_file.read()))
        return data

    def write(self, path: str | Path, data: dict):
        with open(path, "w+") as prec_file:
            encoded_data = _encode_tuple_keys(data)
            j_data = json.dumps(encoded_data, cls=PandasAndNumpyTypeEncoder)
            prec_file.write(j_data)


class PicklePrecomputeReadWriter(PrecomputeReadWriter):
    def read(self, path: str | Path) -> dict:
        with open(path, "rb") as local_prec_file:
            data = pickle.load(local_prec_file)
        return data

    def write(self, path: str | Path, data: dict):
        with open(path, "wb") as prec_file:
            pickle.dump(data, prec_file, protocol=pickle.HIGHEST_PROTOCOL)


def get_read_writer(read_write_type: str) -> "PrecomputeReadWriter":
    """
    Factory method to get the correct `PrecomputeReadWriter` object
    """
    match (read_write_type):
        case "json":
            return JsonPrecomputeReadWriter()
        case "pickle":
            return PicklePrecomputeReadWriter()
        case _:
            raise ValueError(f"Received unsupported read_writer_type {read_write_type}")


def _encode_tuple_keys(value: Any) -> Any:
    if isinstance(value, dict):
        encoded = dict()
        for key, item in value.items():
            encoded_key = json.dumps(key) if isinstance(key, tuple) else key
            encoded[encoded_key] = _encode_tuple_keys(item)
        return encoded
    if isinstance(value, list):
        encoded = [_encode_tuple_keys(item) for item in value]
        return encoded
    return value


def _decode_tuple_keys(value: Any) -> Any:
    if isinstance(value, dict):
        decoded = dict()
        for key, item in value.items():
            decoded_key = _decode_tuple_key(key)
            decoded[decoded_key] = _decode_tuple_keys(item)
        return decoded
    if isinstance(value, list):
        decoded = [_decode_tuple_keys(item) for item in value]
        return decoded
    return value


def _decode_tuple_key(key: str) -> str | tuple:
    if not key.startswith("["):
        return key
    decoded_key = json.loads(key)
    if not isinstance(decoded_key, list):
        return key
    result = tuple(decoded_key)
    return result
