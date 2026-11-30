import astroid.nodes as nodes


def get_timestamp_from(node: nodes.NodeNG) -> int:
    # NOTE: Line numbers are a coarse timestamp, but statements don't share a line after preprocessing.
    timestamp = node.lineno
    if timestamp is None:
        raise TypeError("Timestamp cannot be None")
    return timestamp


def get_root_timestamp(node: nodes.NodeNG) -> int:
    """
    Helper method that returns the statement that exists at
    the module level of which the provided node is part.
    """

    current = node
    timestamp = get_timestamp_from(current)
    while current is not None and not isinstance(current, nodes.Module):
        timestamp = get_timestamp_from(current)
        current = current.parent
    return timestamp
