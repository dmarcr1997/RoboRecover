"""Evaluate one frozen DQN under matched memory and exploration conditions."""
import argparse
import json
from pathlib import Path
import numpy as np
from pit_scout import research, baselines
from pit_scout.environment import Scout


def run(model, env, condition, seed, interval):
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    with (env.session.out/'choices.jsonl').open('w') as log:
        while True:
            suggested = int(model.predict(obs, deterministic=True)[0])
            scheduled = condition.curious and (env.decisions + 1) % interval == 0
            alternative = baselines.explore(*env.inputs(), rng) if scheduled else None
            action = suggested if alternative is None else int(alternative)
            if not env.action_space.contains(action):
                raise ValueError('Action outside the shared decision space')
            print(json.dumps(dict(suggested=suggested, executed=action,
                                  scheduled=scheduled, exploratory=alternative is not None)), file=log)
            obs, _, done, timeout, _ = env.step(action)
            if done or timeout:
                return env.session.stats.copy()


def main():
    research.ready(evaluation=True)
    from stable_baselines3 import DQN
    parser = argparse.ArgumentParser()
    parser.add_argument('seeds', type=int, nargs='+')
    parser.add_argument('--split', choices=['train','eval'], default='train')
    parser.add_argument('--interval', type=int, default=4)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('interval must be positive')
    model = DQN.load('results/dqn', device='cpu')
    out = Path('results')/f'comparison-{args.split}'
    out.mkdir(parents=True, exist_ok=False)
    with (out/'comparison.jsonl').open('w') as f:
        for name, condition in baselines.GROUPS.items():
            env = Scout(args.split, out/name, persistent=condition.persistent)
            try:
                for seed in args.seeds:
                    stats = run(model, env, condition, seed, args.interval)
                    print(json.dumps(dict(group=name, interval=args.interval, **stats)),
                          file=f, flush=True)
            finally:
                env.close()


if __name__ == '__main__':
    main()
