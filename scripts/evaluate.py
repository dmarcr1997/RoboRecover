import argparse
import json
from pathlib import Path
from pit_scout import research,baselines
from pit_scout.environment import Scout


def main():
    research.ready()
    from stable_baselines3 import PPO
    parser = argparse.ArgumentParser()
    parser.add_argument('seeds',type=int,nargs='+')
    parser.add_argument('--deterministic',action=argparse.BooleanOptionalAction,required=True)
    args = parser.parse_args()
    model = PPO.load('results/ppo',device='cpu')
    policies = baselines.strategies()
    policies['ppo'] = lambda seed: lambda obs: model.predict(
        obs,deterministic=args.deterministic)[0]
    out = Path('results/eval')
    out.mkdir(parents=True,exist_ok=False)
    with (out/'comparison.jsonl').open('w') as f:
        for name,factory in policies.items():
            env = Scout('eval',out/name)
            try:
                for seed in args.seeds:
                    model.set_random_seed(seed)
                    act = factory(seed)
                    obs,_ = env.reset(seed=seed)
                    while True:
                        obs,_,done,timeout,_ = env.step(act(obs))
                        if done or timeout:
                            break
                    print(json.dumps(dict(policy=name,**env.session.stats)),file=f,flush=True)
            finally:
                env.close()


if __name__=='__main__':
    main()
