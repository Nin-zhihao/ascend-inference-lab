"""Plan physical-row reuse on validated eager W8 prefill ownership."""


def schedule(owners, counts, slots):
    if len(owners) != slots or len(counts) != 256 or not 128 <= slots < 256:
        raise ValueError('unsupported W8 expert layout')
    windows = []
    row = 0
    for lo in range(0, 256, slots):
        active = [e for e in range(lo, min(lo + slots, 256)) if counts[e]]
        size = sum(counts[e] for e in active)
        if size:
            windows.append((lo, row, size, active))
        row += size

    def simulate(order):
        physical = list(owners)
        published = [-1] * slots
        plan = []
        transfers = 0
        for lo, start, size, active in order:
            load = []
            for expert in active:
                slot = expert - lo
                if physical[slot] != expert:
                    load.append(expert)
                    physical[slot] = expert
                published[slot] = expert
            plan.append((lo, start, size, load))
            transfers += len(load)
        return transfers, plan, published

    # Stable forward ties preserve the original final placement.
    return min((simulate(windows), simulate(reversed(windows))), key=lambda x: x[0])
