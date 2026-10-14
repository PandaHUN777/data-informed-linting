from typing import Sequence

import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer
from dille.ast_transformation.node_factories import build_empty_node
from dille.ast_transformation.types import TransformerRegistration


class ClassRemover(AstroidTransformer):
    """
    Removes all class definitions from the AST.
    """

    def get_initial_registrations(self) -> Sequence[TransformerRegistration]:
        registrations = [
            (nodes.ClassDef, self.__remove_class_def),
        ]
        return registrations

    def __remove_class_def(self, node: nodes.ClassDef) -> nodes.EmptyNode:
        if node.parent is None:
            raise TypeError("node.parent cannot be None")
        stub = build_empty_node(node.parent)
        return stub
