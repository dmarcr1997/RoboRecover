import json
import numpy as np
import pytest
from pit_scout.environment import Session
from pit_scout.maze import generate,validate,WORLD,LAYOUTS
from scripts import demo,train,evaluate


def test_screen(tmp_path):
    for run in range(2):
        s = Session('screen',tmp_path/str(run))
        try:
            assert s.m.nu==6 and s.m.camera('eye').id==0
            assert s.m.ncam == 1
            assert s.m.cam_bodyid[0] == s.m.body('wrist_camera').id
            assert s.m.body('wrist_camera').parentid[0] == s.m.body('wrist_camera_mount').id
            for i in range(3):
                s.execute(f'view {i}')
                assert s.seen == (('movable',(2,1)),)
                assert np.allclose(s.d.ctrl[:5],s.d.qpos[:5],atol=.001)
            rgb = s.frames[0][1]
            assert rgb.shape==(192,192,3) and rgb.std()>5
            if run==0:
                initial = rgb
            else:
                np.testing.assert_array_equal(initial,rgb)
            with pytest.raises(ValueError):
                s.execute('retrieve 2 0')
            for cmd in demo.DEMO:
                s.execute(cmd)
            s.finish('failed')
            stats = json.loads((s.out/'episode.json').read_text())
            assert stats['success'] and stats['moved']==1
            assert len((s.out/'actions.jsonl').read_text().splitlines())==8
            assert (s.out/'eye1.npz').exists()
            assert set(s.public())=={'history','frames','seen','current_task'}
        finally:
            s.close()

def test_task_transitions(tmp_path):
    tasks = [dict(type=k,object='target') for k in ('retrieve','find')]
    s = Session('screen',tmp_path/'session',tasks)
    try:
        assert s.public()['current_task']==tasks[0]
        for cmd in demo.DEMO[:-2]:
            assert not s.execute(cmd)
        assert s.execute('retrieve 2 0')
        delivered = s.d.time
        assert s.public()==dict(current_task=tasks[1],history=(),frames=(),seen=())
        assert s.stats['score']==1 and not s.stats['success']
        assert not s.execute('wait')
        assert s.d.time > delivered
        assert not s.execute('find 2 0')
        assert s.execute('find delivery')
        assert s.completed_tasks==tasks and s.current_task is None
        assert s.stats['success'] and s.stats['score']==2
        assert not s.execute('wait')
        assert s.stats['score']==2
    finally:
        s.close()


def test_observation_requires_new_frame(tmp_path):
    task = dict(type='observe',object='target',attribute='color')
    s = Session('screen',tmp_path/'observe',[task,task])
    try:
        s.execute('view 0')
        assert not s.execute('observe red')  # occluded
        s.execute('move 2 1')
        s.execute('view 0')
        assert not s.execute('observe blue')
        assert s.execute('observe red')
        assert not s.execute('observe red')  # old frame
        s.execute('view 0')
        assert s.execute('observe red')
        assert s.stats['score']==2
    finally:
        s.close()


def test_limits(tmp_path):
    task = dict(type='find',object='target')
    s = Session('screen',tmp_path/'limits',[task]*3,budget=3.05)
    try:
        for _ in range(3):
            assert not s.execute('find delivery')
        assert s.stats['failed_tasks']==1
        s.execute('skip')
        assert s.d.time==pytest.approx(3)
        assert s.stats['failed_tasks']==2
        s.execute('wait')
        assert s.stopped and not s.stats['score']
    finally:
        s.close()


@pytest.mark.parametrize('name',['edge','open','test'])
def test_catalog(name,tmp_path):
    s = Session(name,tmp_path/name)
    try:
        if name=='edge':
            s.execute('view 0')
            assert not any(k=='target' for k,c in s.seen)
        s.execute('view 2')
        cell = next(c for k,c in s.seen if k=='target')
        s.execute('retrieve %d %d'%cell)
        assert s.stats['success']
    finally:
        s.close()


def test_guardrails(monkeypatch):
    from pit_scout import research
    monkeypatch.setattr(research, "PENDING", {4})
    for i in range(10):
        assert generate(i,'train')==generate(i,'train')!=generate(i,'eval')
    limits = np.tile([-3.,3.],(5,1))
    with pytest.raises(ValueError):
        validate(dict(LAYOUTS['screen'],target=[2,1]),WORLD,limits)
    with pytest.raises(ValueError):
        validate(LAYOUTS['screen'],dict(WORLD,delivery=[1,1]),limits)
    for main in (train.main,evaluate.main):
        with pytest.raises(RuntimeError,match='TODO-04'):
            main()


def test_late_delivery(tmp_path):
    s = Session('screen',tmp_path/'late',[dict(type='retrieve',object='target')])
    try:
        for cmd in demo.DEMO[:-2]:
            s.execute(cmd)
        s.budget = s.d.time + .1
        assert not s.execute('retrieve 2 0')
        record = json.loads((s.out/'actions.jsonl').read_text().splitlines()[-1])
        assert record['placement'] and record['outcome']=='late'
        assert s.stopped and s.stats['score']==0
    finally:
        s.close()


def test_failed_moves(tmp_path,monkeypatch):
    s = Session('screen',tmp_path/'miss',[dict(type='find',object='movable:0')])
    try:
        monkeypatch.setattr(s.arm,'relocate',lambda *args: None)
        for _ in range(3):
            s.execute('view 0')
            assert not s.execute('move 2 1')
        assert s.stats['failed_manipulations']==3 and s.stats['errors']==0
        assert s.stats['failed_tasks']==1 and s.slot==0
    finally:
        s.close()
