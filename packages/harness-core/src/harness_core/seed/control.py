"""Control module (seed): a fixed turn limit and nothing else."""

TURN_LIMIT = 12


def pre_turn(state):
    if state["turn"] >= TURN_LIMIT:
        return {"stop": "turn_limit"}
    return None
