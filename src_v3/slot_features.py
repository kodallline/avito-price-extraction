"""Text features of ranked candidates."""
import numpy as np

from src import modeling as m


def candidate_text(data, owner, raw, cache):
    result = []
    for i, value in zip(owner, raw):
        row, _, alternatives = data.entries[i]
        key = row.split, row.row0
        if key not in cache:
            before, after = m.neighbor_maps(row.messages)
            cache[key] = {c["raw"]: m.marked_text(row, c, before, after) for c in alternatives}
        result.append(cache[key][value])
    return np.asarray(result, object)
