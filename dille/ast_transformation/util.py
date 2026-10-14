from typing import Tuple

import astroid.nodes as nodes

from dille.ast_transformation.types import NodeWithBody


class NameGenerator:
    def __init__(self, *, format: str, counter_start: int = 0):
        self.__name_format = format
        self.__counter = counter_start
        if self.__counter < 0:
            raise ValueError("counter cannot be negative")
        self._verify_format()

    def _verify_format(self):
        self.get_next_name()

    def get_next_name(self) -> str:
        next_name = self.__name_format.format(value=self.__counter)
        self.__counter += 1
        return next_name


def get_body_and_root_statement(node: nodes.NodeNG) -> Tuple[NodeWithBody, nodes.NodeNG]:
    if node.parent is None:
        raise TypeError("node.parent cannot be None")
    node_with_body = node.parent
    current = node
    # We go up until we find the node of which we're inside the body code.
    while not isinstance(node_with_body, NodeWithBody) or (
        current not in node_with_body.body
        and (not isinstance(node_with_body, nodes.If) or current not in node_with_body.orelse)
    ):
        if node_with_body is None:
            raise TypeError("node_with_body cannot be None")
        current = node_with_body
        node_with_body = node_with_body.parent
    return node_with_body, current
