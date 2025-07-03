
import astroid


def stringify(node: astroid.NodeNG) -> str:
    s_node = " ".join(ele.strip() for ele in str(node).split('\n'))
    return s_node
