import json
from pathlib import Path
import gymnasium as gym
import mujoco as mj
import numpy as np
from .maze import WORLD, LAYOUTS, generate
from .simulation import build
from .controller import Arm
from .camera import capture
from .perception import detect


class Session:
    """Manual command protocol. Only public() crosses the policy boundary."""
    def __init__(self,name,out,w=WORLD):
        self.name,self.out,self.w = name,Path(out),w
        self.out.mkdir(parents=True,exist_ok=False)
        self.m,self.d = build(name,w)
        self.arm = Arm(self.m,self.d,w)
        n = w['camera']['pixels']
        self.renderer = mj.Renderer(self.m,n,n)
        self.history = []
        self.frames = []
        self.seen = ()
        self.slot = 0
        self.stopped = False
        self.stats = dict(layout=name,inspections=0,moved=0,unnecessary=None,
                          success=False,reward=None,failure=None,seconds=0.)

    def public(self):
        return dict(history=tuple(self.history),frames=tuple(self.frames),seen=self.seen)

    def inspect(self,index):
        self.arm.viewpoint(index)
        rgb,depth,p = capture(self.renderer,self.d,self.w['camera']['fovy'])
        self.seen = detect(rgb,p,self.w)
        self.frames.append((index,rgb,depth,self.seen))
        np.savez_compressed(self.out/f'eye{len(self.frames)}.npz',rgb=rgb,depth=depth)
        self.stats['inspections'] += 1

    def execute(self,command):
        parts = command.split()
        if self.stopped or not parts:
            raise ValueError('inactive or empty command')
        if parts[0]=='view' and len(parts)==2 and parts[1] in map(str,range(len(self.w['views']))):
            self.inspect(int(parts[1]))
        elif command=='stop':
            self.stopped = True
        elif command=='wait':
            mj.mj_step(self.m,self.d,nstep=50)
        elif parts[0] in ('move','retrieve') and len(parts)==3:
            cell = tuple(map(int,parts[1:]))
            kind = 'target' if parts[0]=='retrieve' else 'movable'
            if (kind,cell) not in self.seen:
                raise ValueError('inspect first and use a current detection')
            if kind=='target':
                self.arm.retrieve(cell)
            else:
                if self.slot>=2:
                    raise ValueError('no removal slot')
                self.arm.relocate(kind,cell,self.w['removal'][self.slot])
                self.slot += 1
            self.seen = ()
        else:
            raise ValueError('unknown manual command')
        self.history.append(command)
        self.measure()
        with (self.out/'actions.jsonl').open('a') as f:
            print(json.dumps(dict(command=command,seen=self.seen,**self.stats)),file=f)

    def measure(self):
        # Evaluator only. Never return these fields to feature/baseline code.
        def inside(i,p):
            pos = self.d.body(f'b{i}').xpos
            return bool(np.linalg.norm(pos[:2]-p)<.012 and pos[2]<.025)
        count = len(LAYOUTS[self.name]['movable'])
        self.stats.update(success=inside(0,self.w['delivery']),seconds=self.d.time,
                          moved=sum(any(inside(i+1,p) for p in self.w['removal'])
                                    for i in range(count)))

    def finish(self,reason):
        self.stats['failure'] = None if self.stats['success'] else reason
        (self.out/'episode.json').write_text(json.dumps(self.stats,indent=2))

    def close(self):
        self.renderer.close()


class Scout(gym.Env):
    def __init__(self,split,out):
        from . import research as spec
        self.specification = spec
        self.observation_space = spec.observation_space()
        self.action_space = gym.spaces.Discrete(spec.action_count())
        self.split,self.out,self.session = split,Path(out),None
        self.index = 0

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.close()
        self.index += 1
        self.decisions = 0
        name = generate(int(self.np_random.integers(2**31)),self.split)
        self.session = Session(name,self.out/str(self.index))
        self.session.stats.update(seed=seed,reward=0.)
        return self.specification.encode(self.session.public()),{}

    def step(self,action):
        from .reward import reward
        s = self.session
        before = s.public()
        self.specification.dispatch(int(action),before,s.execute)
        after = s.public()
        value = float(reward(before,action,after,s.stats['success']))
        s.stats['reward'] += value
        done = s.stopped or s.stats['success']
        with (s.out/'decisions.jsonl').open('a') as f:
            print(json.dumps(dict(action=int(action),reward=value)),file=f)
        self.decisions += 1
        timeout = self.decisions >=self.specification.horizon()
        if done or timeout:
            s.stats['unnecessary'] = self.specification.unnecessary(after)
            s.finish('stopped' if s.stopped else 'horizon')
        return self.specification.encode(after),value,done,timeout,{}

    def close(self):
        if self.session:
            self.session.close()
            self.session = None
