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
            assert set(s.public())=={'history','frames','seen'}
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


def test_guardrails():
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
