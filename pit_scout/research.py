"""Project 1 research decisions. See HUMAN_TODOS.md for completion checks."""
PENDING = {1, 2, 3, 4, 5, 6}


def ready(*, evaluation=False):
    # Scheduled curiosity is an evaluation intervention, outside DQN replay.
    pending = PENDING if evaluation else PENDING - {5}
    if pending:
        raise RuntimeError('Complete HUMAN_TODOS.md before experiments: ' +
                           ', '.join(f'TODO-{i:02}' for i in sorted(pending)))


def observation_space():
    """TODO-01. Fixed Gym Box for all four groups and terminal observations."""
    raise NotImplementedError('TODO-01')


def encode(public, beliefs):
    """TODO-01. Convert current task, wrist observations and location beliefs to features."""
    raise NotImplementedError('TODO-01')


def action_count():
    """TODO-02. Size of the shared discrete action set."""
    raise NotImplementedError('TODO-02')


def dispatch(action, public, beliefs, execute):
    """TODO-02. Translate one decision to a command, including invalid-action handling."""
    raise NotImplementedError('TODO-02')


def horizon():
    """TODO-02. Decision safety limit for loops of zero-time reports."""
    raise NotImplementedError('TODO-02')


def assignments(layout, seed):
    """TODO-04. Return a reproducible task sequence. Only the evaluator calls this."""
    raise NotImplementedError('TODO-04')


def training():
    """TODO-06. Return (DQN kwargs including seed, total timesteps). CPU and MLP fixed."""
    raise NotImplementedError('TODO-06')
