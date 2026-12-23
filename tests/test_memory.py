import pytest

from pit_scout.baselines import Belief, Memories
from pit_scout.environment import Session


def test_lookup_and_occlusion():
    memory = Memories()
    frame = {"seen": (("movable",(1,1)), ("movable",(4,4)), ("target",(2,1)))}
    memory.update(frame)
    memory.update(frame)
    memory.update({"seen": ()})
    assert memory.recall((0,0)) is None
    assert memory.locate("movable") == ((1,1),(4,4))
    memory.moved((1,1), "removal 0")
    assert memory.recall((1,1)).status == "uncertain"
    assert memory.recall((2,1)).status == "uncertain"
    assert memory.recall((4,4)).status == "observed"
    assert memory.recall("removal 0") == Belief("movable","estimated")
    assert memory.locate("target") == ()
    assert memory.locate("target",include_uncertain=True) == ((2,1),)


def test_failed_prediction_corrected_by_sighting():
    memory = Memories()
    frame = {"seen": (("target",(2,1)),)}
    memory.update(frame)
    memory.moved((2,1),"delivery")
    assert memory.locate("target") == ("delivery",)
    memory.update(frame)
    assert memory.recall("delivery") is None
    assert memory.recall((2,1)) == Belief("target","observed")


def test_levels_do_not_overwrite_one_another():
    memory = Memories()
    memory.update({"seen": (("movable",(1,1,0)), ("target",(1,1,1)))})
    assert memory.recall((1,1,0)).kind == "movable"
    assert memory.locate("target") == ((1,1,1),)


@pytest.mark.parametrize("persistent", [False, True], ids=["A-C","B-D"])
def test_task_and_session_boundaries(tmp_path,persistent):
    memory = Memories(persistent=persistent)
    tasks = [dict(type="retrieve",object="target"),dict(type="find",object="target")]
    session = Session("screen",tmp_path/"first",tasks,memory=memory)
    try:
        session.execute("view 0")
        assert memory.recall((2,1)) == Belief("movable","observed")
        assert memory.locate("target") == ()
        session.execute("move 2 1")
        assert memory.recall("removal 0").status == "estimated"
        session.execute("view 0")
        assert memory.recall((2,0)).kind == "target"
        assert session.execute("retrieve 2 0")
        assert session.public()["frames"] == ()
        assert memory.locate("target") == (("delivery",) if persistent else ())
        assert bool(memory.locate("movable")) == persistent
    finally:
        session.close()
    fresh = Session("screen",tmp_path/"second",memory=memory)
    try:
        assert memory.locate("target",include_uncertain=True) == ()
        assert memory.locate("movable",include_uncertain=True) == ()
    finally:
        fresh.close()
