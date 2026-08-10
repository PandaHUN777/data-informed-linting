from typing import Literal

from dille.exceptions.dille_exception import DilleException

_VALID_NUMBER_RANGE = (0, 9999)
_FILL_LENGTH = 4


class PylintIDCounter:
    def __init__(self, id_type: Literal["C", "R", "W", "E", "F", "I"], id_number: int = 0):
        if id_number < _VALID_NUMBER_RANGE[0] or id_number > _VALID_NUMBER_RANGE[1]:
            raise DilleException(f"ID starting number {id_number} is invalid")
        self._id_type = id_type
        self._id_number = id_number

    def get_next(self) -> str:
        self._id_number += 1
        code = str(self._id_number).zfill(_FILL_LENGTH)
        code = f"{self._id_type}{code}"
        return code
