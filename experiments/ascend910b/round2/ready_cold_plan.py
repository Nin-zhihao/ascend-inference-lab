"""Reference planning for one dispatch, two disjoint MLPs, one combine."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Partition:
    experts: tuple[int, ...]
    group_counts: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]


def partition_groups(group_counts, ready, *, ready_slots=None):
    """Split native logical groups; optionally order ready groups by physical slot."""
    n = len(group_counts)
    ready = set(ready)
    if any(not 0 <= expert < n for expert in ready):
        raise ValueError('ready expert outside dispatch groups')
    if ready_slots is not None and (ready != set(ready_slots)
                                    or len(set(ready_slots.values())) != len(ready)
                                    or any(slot < 0 for slot in ready_slots.values())):
        raise ValueError('ready slots must be unique valid owners')
    parts = [[], []]
    row = 0
    for expert, count in enumerate(group_counts):
        if type(count) is not int or count < 0:
            raise ValueError('expected native nonnegative group counts, not cumulative ends')
        if count:
            parts[expert not in ready].append((expert, count, row))
        row += count
    if ready_slots is not None:
        parts[0].sort(key=lambda group: ready_slots[group[0]])
    output = []
    for part in parts:
        experts, sizes, spans = [], [], []
        for expert, count, row in part:
            experts.append(expert)
            sizes.append(count)
            if spans and spans[-1][1] == row:
                spans[-1] = (spans[-1][0], row + count)
            else:
                spans.append((row, row + count))
        output.append(Partition(tuple(experts), tuple(sizes), tuple(spans)))
    return tuple(output)
