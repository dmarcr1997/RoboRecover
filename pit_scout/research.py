"""Human-owned interfaces. Remove a gate only after its completion checks."""
PENDING = {1,2,3,4,5,6}


def ready():
    if PENDING:
        raise RuntimeError('Complete HUMAN_TODOS.md before experiments: '+
                           ', '.join(f'TODO-{i:02}' for i in sorted(PENDING)))


def observation_space():
    raise NotImplementedError('TODO-01')


def encode(public):
    raise NotImplementedError('TODO-01')


def action_count():
    raise NotImplementedError('TODO-02')


def dispatch(action,public,execute):
    raise NotImplementedError('TODO-02')


def horizon():
    raise NotImplementedError('TODO-02')


def training():
    """Return policy, PPO keyword dictionary and total timesteps."""
    raise NotImplementedError('TODO-06')


def unnecessary(public):
    raise NotImplementedError('TODO-04')
