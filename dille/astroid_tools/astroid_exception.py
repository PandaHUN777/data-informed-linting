from astroid import nodes

from dille.exceptions import DilleException


class DilleAstroidNodeException(DilleException):
    """
    Base class for exceptions that involve astroid objects, and want to add
    the stringified astroid object as complementary information.
    """

    def __init__(self, *args):
        node_args = (arg for arg in args if isinstance(arg, nodes.NodeNG))
        str_node_args = (ele.as_string() for ele in node_args)
        str_node_args = (f'`{ele}`' for ele in str_node_args)
        str_node_args = ", ".join(str_node_args)
        message = f'Involved astroid nodes: [{str_node_args}]'
        super().__init__(message, *args)
