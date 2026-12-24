"""Exercise the plumbing with test doubles, without designing a research policy."""
import json
import gymnasium as gym
import numpy as np
import pytest
from pit_scout import baselines, research, reward
from pit_scout.environment import Scout
from scripts.evaluate import run


class StubPolicy:
    def predict(self, obs, deterministic):
        assert deterministic
        return np.array(0), None


def test_matched_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(research, 'observation_space', lambda: gym.spaces.Box(0, 1, (1,)))
    monkeypatch.setattr(research, 'action_count', lambda: 2)
    monkeypatch.setattr(research, 'assignments', lambda layout, seed:
                        [dict(type='find', object='target')]*2)
    monkeypatch.setattr(research, 'encode', lambda public, beliefs:
                        np.array([bool(beliefs)], dtype=np.float32))
    monkeypatch.setattr(research, 'dispatch', lambda action, public, beliefs, execute:
                        execute('view 2' if not public['history'] else 'skip'))
    monkeypatch.setattr(research, 'horizon', lambda: 10)
    monkeypatch.setattr(reward, 'reward', lambda *args: 0.)
    monkeypatch.setattr(baselines, 'explore', lambda public, beliefs, rng: 1)
    scenarios = set()
    for name, group in baselines.GROUPS.items():
        env = Scout('train', tmp_path/name, persistent=group.persistent)
        try:
            stats = run(StubPolicy(), env, group, 7, 4)
            scenarios.add((stats['layout'], stats['scenario_seed']))
            assert stats['failed_tasks']==2
            assert bool(env.inputs()[1]) == (name in 'BD')
            log = (env.session.out/'choices.jsonl').read_text().splitlines()
            assert [json.loads(row)['executed'] for row in log] == [0,0,0,int(name in 'CD')]
        finally:
            env.close()
    assert len(scenarios)==1


def test_exploration_gate(monkeypatch):
    monkeypatch.setattr(research,'PENDING',{5})
    research.ready()
    with pytest.raises(RuntimeError,match='TODO-05'):
        research.ready(evaluation=True)
