import json
from pathlib import Path
import gymnasium as gym
import mujoco as mj
import numpy as np
from .maze import WORLD, LAYOUTS, generate, xy
from .simulation import build
from .controller import Arm
from .camera import capture
from .perception import detect, locations

class Session:
    """Expose wrist observations and commanded motions to optional agent memory."""
    def __init__(self,name,out,tasks=None, w=WORLD, *, budget=None, memory=None):
        self.name,self.out,self.w = name,Path(out),w
        self.tasks = [dict(task) for task in (tasks or [])]
        if budget is not None and (not np.isfinite(budget) or budget <= 0):
            raise ValueError('budget must be positive')
        self.budget = budget
        self.positions = locations(w)
        self.objects = {'target': 0}
        for i in range(len(LAYOUTS[name]['movable'])):
            self.objects[f'movable:{i}'] = i+1
        for task in self.tasks:
            kind = task.get('type')
            if kind not in ('find','observe','retrieve') or task.get('object') not in self.objects:
                raise ValueError('unknown task or object')
            if kind == 'retrieve' and task['object'] != 'target':
                raise ValueError('only the target can be retrieved')
            if kind == 'observe' and task.get('attribute','color') != 'color':
                raise ValueError('only color observations are supported')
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
        self._verified = False
        self.stats = dict(layout=name,inspections=0,moved=0,unnecessary=None,
                          success=False,reward=None,failure=None,seconds=0.)
        self.stats.update(score=0, errors=0, failed_manipulations=0, failed_tasks=0)
        self.failed_tasks = []
        self._reset_attempts()
        self.task_index = 0
        self.completed_tasks = []
        self.memory = memory
        if memory is not None:
            memory.reset()

    def _reset_attempts(self):
        self._errors = self._misses = 0
        self._observed = False
        self._frame_start = len(self.frames)
        self._action_start = len(self.history)

    def public(self):
        return dict(history=tuple(self.history[self._action_start:]),
                    frames=tuple(self.frames[self._frame_start:]), seen=self.seen,
                    current_task=dict(self.current_task) if self.current_task else None)

    @property
    def current_task(self):
        if self.task_index < len(self.tasks):
            return self.tasks[self.task_index]
        return None

    def advance_task(self, completed=True):
        if self.current_task is None:
            return
        records = self.completed_tasks if completed else self.failed_tasks
        records.append(self.current_task)
        self.task_index += 1
        if self.memory is not None:
            self.memory.next_task()
        self.seen = ()
        self._reset_attempts()
        self.stats.update(score=len(self.completed_tasks), failed_tasks=len(self.failed_tasks),
                          success=self.current_task is None and not self.failed_tasks)

    def inspect(self,index):
        self.arm.viewpoint(index)
        rgb,depth,p = capture(self.renderer,self.d,self.w['camera']['fovy'])
        self.seen = detect(rgb,p,self.w)
        if self.current_task and self.current_task['type']=='observe':
            i = self.objects[self.current_task['object']]
            kind = 'target' if i == 0 else 'movable'
            self._observed |= any(k == kind and self._inside(i,self.positions[cell])
                                  for k,cell in self.seen)
        self.frames.append((index,rgb,depth,self.seen))
        if self.memory is not None:
            self.memory.update(self.public())
        np.savez_compressed(self.out/f'eye{len(self.frames)}.npz',rgb=rgb,depth=depth)
        self.stats['inspections'] += 1

    def execute(self,command):
        parts = command.split()
        if self.stopped or not parts:
            raise ValueError('inactive or empty command')
        task = self.current_task
        index = self.task_index
        action = parts[0]
        self._verified = False
        placement = None
        command = ' '.join(parts)
        if action in ('find','observe'):
            if not task or task['type'] != action:
                raise ValueError('report must match the active assignment')
            if action == 'find':
                self._location(parts[1:])
            elif len(parts) != 2:
                raise ValueError('use observe COLOR')
        elif command == 'skip' and task:
            mj.mj_step(self.m,self.d,nstep=round(3/self.m.opt.timestep))
        elif parts[0]=='view' and len(parts)==2 and parts[1] in map(str,range(len(self.w['views']))):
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
                if self.memory is not None:
                    self.memory.moved(cell, 'delivery')
                self._verified = placement = self._verify_delivery()
            else:
                if self.slot>=2:
                    raise ValueError('no removal slot')
                # Identify the body at the reported cell for scoring only.
                body = next((i for i in self.objects.values()
                             if i and self._inside(i,xy(cell,self.w))),None)
                destination = self.w['removal'][self.slot]
                self.arm.relocate(kind,cell,destination)
                if self.memory is not None:
                    self.memory.moved(cell, f'removal {self.slot}')
                placement = body is not None and self._inside(body,destination)
                if placement:
                    self.slot += 1
            self.seen = ()
        else:
            raise ValueError('unknown manual command')
        self.history.append(command)
        completed = self.measure(command)
        outcome = 'pending'
        if task:
            if self.budget is not None and self.d.time > self.budget + 1e-9:
                outcome = 'late'
            elif completed:
                outcome = 'completed'
                self.advance_task()
            elif action in ('find','observe'):
                self._errors += 1
                self.stats['errors'] += 1
                outcome = 'incorrect'
            elif placement is False:
                self._misses += 1
                self.stats['failed_manipulations'] += 1
                outcome = 'missed'
            if outcome != 'late' and (command == 'skip' or max(self._errors,self._misses) >= 3):
                outcome = 'skipped' if command == 'skip' else 'failed'
                self.advance_task(completed=False)
        if self.budget is not None and self.d.time >= self.budget - 1e-9:
            self.stopped = True
        with (self.out/'actions.jsonl').open('a') as f:
            print(json.dumps(dict(command=command,seen=self.seen,task=task,
                                  index=index,outcome=outcome,placement=placement,**self.stats)),file=f)
        return completed

    def _location(self, args):
        key = ' '.join(args)
        if len(args)==2 and all(v in ('0','1','2','3','4') for v in args):
            key = tuple(map(int,args))
        if key in self.positions:
            return self.positions[key]
        raise ValueError('use find X Y, find delivery or find removal 0/1')

    def _inside(self,i,point):
        pos = self.d.body(f'b{i}').xpos
        return bool(np.linalg.norm(pos[:2]-point)<.012 and pos[2]<.025)

    def _verify_delivery(self):
        # The arm has released and withdrawn. Check every physics step.
        for _ in range(round(1/self.m.opt.timestep)):
            mj.mj_step(self.m,self.d)
            if not self._inside(0,self.w['delivery']):
                return False
        return True

    def measure(self,command=''):
        """Update evaluator metrics and check only the command just executed."""
        count = len(LAYOUTS[self.name]['movable'])
        self.stats.update(seconds=self.d.time,
                          moved=sum(any(self._inside(i+1,p) for p in self.w['removal'])
                                    for i in range(count)))
        parts = command.split()
        if not self.tasks:
            if parts and parts[0]=='retrieve':
                self.stats['success'] = self._verified
            return False
        task = self.current_task
        if not task or not parts or parts[0] != task['type']:
            return False
        if self.budget is not None and self.d.time > self.budget + 1e-9:
            return False
        i = self.objects[task['object']]
        if parts[0]=='find':
            return self._inside(i,self._location(parts[1:]))
        if parts[0]=='observe':
            color = 'red' if i == 0 else 'blue'
            return self._observed and parts[1:] == [color]
        return self._verified and self._inside(i,self.w['delivery'])

    def finish(self,reason):
        self.stats['failure'] = None if self.stats['success'] else reason
        (self.out/'episode.json').write_text(json.dumps(self.stats,indent=2))

    def close(self):
        self.renderer.close()


class Scout(gym.Env):
    """One episode spans multiple assignments. Only the evaluator knows the layout."""

    def __init__(self, split, out, *, persistent=None, budget=120):
        from . import research as spec
        self.specification = spec
        self.observation_space = spec.observation_space()
        self.action_space = gym.spaces.Discrete(spec.action_count())
        self.split, self.out, self.session = split, Path(out), None
        self.persistent, self.budget = persistent, budget
        self.index = 0

    def inputs(self):
        # Copy immutable beliefs so a transition cannot mutate its own 'before' state.
        return self.session.public(), self.session.memory.snapshot()

    def reset(self, *, seed=None, options=None):
        from .memory import Memories
        super().reset(seed=seed)
        self.close()
        self.index += 1
        self.decisions = 0
        scenario_seed = int(self.np_random.integers(2**31))
        name = generate(scenario_seed, self.split)
        tasks = list(self.specification.assignments(name, scenario_seed))
        if not tasks:
            raise ValueError("Expected at least one assignment")
        persistent = self.persistent
        if persistent is None:
            persistent = bool(self.np_random.integers(2))
        memory = Memories(persistent=persistent)
        self.session = Session(name, self.out/str(self.index), tasks=tasks,
                               budget=self.budget, memory=memory)
        self.session.stats.update(seed=seed, scenario_seed=scenario_seed,
                                  persistent=persistent, reward=0.)
        return self.specification.encode(*self.inputs()), {}

    def step(self, action):
        from .reward import reward
        s = self.session
        before = self.inputs()
        start, score = s.d.time, s.stats["score"]
        self.specification.dispatch(int(action), *before, s.execute)
        after = self.inputs()
        elapsed = s.d.time - start
        points = s.stats["score"] - score
        value = float(reward(before, int(action), after, points, elapsed))
        s.stats["reward"] += value
        self.decisions += 1
        expired = s.d.time >= self.budget - 1e-9
        done = s.current_task is None or (s.stopped and not expired)
        timeout = not done and (expired or self.decisions >= self.specification.horizon())
        with (s.out/'decisions.jsonl').open('a') as f:
            print(json.dumps(dict(action=int(action), reward=value,
                                  points=points, elapsed=elapsed)), file=f)
        if done or timeout:
            reason = "deadline" if expired else "decision limit" if timeout else "ended"
            s.finish(reason)
        return self.specification.encode(*after), value, done, timeout, {}

    def close(self):
        if self.session:
            self.session.close()
            self.session = None
