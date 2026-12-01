"""Action module (seed): tool calls and tool output pass through untouched."""


def pre_tool(state, call):
    return None


def post_tool(state, call, result):
    return None
