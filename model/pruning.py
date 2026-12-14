import math

import torch


def select_active(scores, active, count):
    """Keep the top absolute scores, resolving ties by the smallest index."""
    if not 0 < count <= active.numel() or scores.shape != active.shape:
        raise ValueError("The requested count must fit the active mask.")
    if count == active.numel():
        return active.sort().values

    by_index = active.argsort()
    ranked = scores[by_index].abs().argsort(descending=True, stable=True)
    return active[by_index[ranked[:count]]].sort().values


def pruning_schedule(nodes, width, budget, variable_rate, parameter_rate, heads):
    """Yield the distinct mask sizes in the geometric pruning schedule."""
    if not 1 <= budget <= nodes:
        raise ValueError("The sensor budget must be between one and the number of nodes.")
    if not 0 < variable_rate < 1 or not 0 <= parameter_rate < 1:
        raise ValueError("Use 0 < rb < 1 and 0 <= rp < 1.")
    if heads < 1 or width % heads:
        raise ValueError("The attention width must be divisible by the number of heads.")
    if nodes == budget:
        yield nodes, width
        return

    previous = (nodes, width)
    step = 0
    while previous[0] > budget:
        step += 1
        keep_nodes = max(budget, math.floor(nodes * (1 - variable_rate) ** step))
        keep_width = math.floor(width * (1 - parameter_rate) ** step)
        keep_width = max(heads, keep_width // heads * heads)
        current = keep_nodes, keep_width
        if current != previous:
            yield current
            previous = current
