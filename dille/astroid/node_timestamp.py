import astroid.nodes as nodes


def get_timestamp_from(node: nodes.NodeNG) -> int:
    # TODO: This is a very course timestep and causes issues when comparing separate statements on the same line.
    # This is no longer a real risk, though, as we preprocess the scripts.
    timestamp = node.lineno
    if timestamp is None:
        raise ValueError("Timestamp cannot be None")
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
