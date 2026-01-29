import astroid.nodes as nodes

from dille.exceptions.dille_exception import DilleException

from dille.util.command_helper import CommandHelper


class AstroidCommandHelper(CommandHelper):
    """
    Allows you to implement a astroid method handler like the `visit_*`
    methods provided by Pylint, such that, depending on the astroid node
    that is passed as an argument, the called method changes.
    """

    def __init__(self, subject, command_prefix):
        super().__init__(subject, command_prefix, self._astroid_object_to_key, pass_key_to_command=True)

    def safe_call(self, node: nodes.NodeNG, **kwargs):
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        return super().safe_call(node, **kwargs)

    def call(self, node: nodes.NodeNG, **kwargs):
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        return super().call(node, **kwargs)

    def get_command(self, node: nodes.NodeNG):
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        return super().get_command(node)

    def _astroid_object_to_key(self, node: nodes.NodeNG):
        # TODO: Use CamelCase such that it's consistent with `NodeVisitor` and `ASTWalker`
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        clz = node.__class__.__name__.lower()
        method_key = f"{self._command_prefix}{clz}"
        return method_key
