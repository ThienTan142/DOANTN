"""Execution grouping only: never change the registered sampler/update groups."""

POLICY_NAME = 'T4_GROUP_COALESCE_V2_MAX16'


def chunks(group, maximum, frame_lengths, variant):
    if type(maximum) is not int or maximum not in (1, 2, 4, 8, 16):
        raise ValueError('microbatch must be 1, 2, 4, 8 or 16')
    output, pending, padded = [], [], None
    for base in group:
        width = max(frame_lengths[i] for i in base)
        # Conformer convolution sees padded cells. Only merge equal padding
        # widths, so the sequence boundary computations remain unchanged.
        if pending and (len(pending)+len(base) > maximum or
                        (variant == 'model3' and padded != width)):
            output.append(pending)
            pending = []
        if len(base) > maximum:
            output.extend(base[i:i+maximum] for i in range(0, len(base), maximum))
        else:
            pending.extend(base)
            padded = width
    if pending:
        output.append(pending)
    return output


def choose_batch(rows, total_mib):
    baseline = next(row for row in rows if row['batch'] == 2)
    if not baseline['passed']:
        raise RuntimeError('baseline batch2 probe failed; do not train')
    safe = [row for row in rows if row['passed'] and
            row['peak_mib'] < min(total_mib*0.8, total_mib-2048)]
    smaller = [row for row in safe if row['batch'] <= 8]
    if smaller:
        prior_fastest = min(row['seconds'] for row in smaller)
        safe = [row for row in safe if row['batch'] <= 8 or row['seconds'] < prior_fastest*0.95]
    candidates = [row for row in safe if row['seconds'] < baseline['seconds']*0.95]
    return min(candidates, key=lambda row: row['seconds'])['batch'] if candidates else 2


def resume_identity(stored, base, policy, approved_previous=()):
    if stored == base:
        return base
    extended = dict(base, execution_policy=policy)
    if stored == extended:
        return extended
    for previous in approved_previous:
        if stored == dict(base, execution_policy=previous):
            return stored
    raise ValueError('checkpoint identity differs beyond the approved batching adapter')


def resume_batch(selected, progress, migrating):
    if selected not in (2, 4, 8, 16):
        raise ValueError('unverified microbatch')
    if migrating and not progress.get('oom_reductions', 0):
        return selected
    return min(selected, progress.get('micro_batch', selected))
