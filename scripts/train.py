from pit_scout.research import ready,training
from pit_scout.environment import Scout


def main():
    ready()
    from stable_baselines3 import PPO
    policy,kwargs,budget = training()
    env = Scout('train','results/train')
    try:
        model = PPO(policy,env,device='cpu',**kwargs)
        model.learn(total_timesteps=budget)
        model.save('results/ppo')
    finally:
        env.close()


if __name__=='__main__':
    main()
