from typing import Any

import astroid.nodes as nodes


class PropertyContainer:
    def __init__(self, node: nodes.NodeNG):
        self._properties = dict()
        self._node = node

    def __getitem__(self, key: str):
        return self._properties[key]

    def __setitem__(self, key: str, value: Any):
        if key in self._properties:
            raise ValueError(f"Property '{key}' already exists.")
        self._properties[key] = value

    def __contains__(self, key: str):
        return key in self._properties

    def get_node(self) -> nodes.NodeNG:
        return self._node
