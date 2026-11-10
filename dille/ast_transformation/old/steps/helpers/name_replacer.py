import ast
from collections.abc import Sequence
from copy import deepcopy

from dille.ast_transformation.old.steps.trace_decorator import trace_new_nodes


class NameReplacer(ast.NodeTransformer):
    def __init__(
        self,
        old_names: Sequence[ast.Name] | ast.Name,
        new_names: Sequence[str] | str,
    ):
        if isinstance(old_names, ast.AST):
            old_names = [old_names]
        if isinstance(new_names, str):
            new_names = [new_names]
        self._mapping = {old_name.id: new_name for old_name, new_name in zip(old_names, new_names, strict=True)}

    @trace_new_nodes
    def visit_Name(self, node: ast.Name):
        if node.id in self._mapping:
            new_name_id = self._mapping[node.id]
            new_name = ast.Name(id=new_name_id, ctx=deepcopy(node.ctx))
            return new_name
        return node
