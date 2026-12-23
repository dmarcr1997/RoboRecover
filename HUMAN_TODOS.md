# PIT Scout | Pilot checklist

**Start with step 3.** Session already limits public history to the current task. Implement agent memory next. [RESEARCH.md](RESEARCH.md) holds the full protocol.

- [x] **1. Run two tasks without resetting the world.** In [tests/test_scout.py](tests/test_scout.py), copy the setup from `test_screen` into a new test. In [pit_scout/environment.py](pit_scout/environment.py), add task transitions to `Session`. Use [scripts/demo.py](scripts/demo.py) for the retrieval commands. First retrieve the target, then ask where it is. Pass when the target stays in the delivery area, the clock continues and only the second assignment is currently visible.

- [x] **2. Score each assignment once.** In [environment.py](pit_scout/environment.py), extend `Session.execute` and `measure` using the [scoring rules](RESEARCH.md#scoring). Keep ground truth inside the evaluator. Pass when delivery earns one point after the stability check, a correct later report earns another, and incidental sightings, retries and late completions add nothing.

- [ ] **3. Control what agents remember.** In [environment.py](pit_scout/environment.py), scope `Session.public()` to the current task. In [pit_scout/baselines.py](pit_scout/baselines.py), store camera-derived observations separately for B and D. Pass when only B and D can recall a prior sighting without looking again and a new session clears everyone's memory.

- [ ] **4. Implement the four agents.** In [baselines.py](pit_scout/baselines.py), implement `strategies()` with one shared task strategy. A has neither feature, B has memory, C explores every fourth action, D has both. Pass when a log shows which inspections were exploratory and which earlier sightings influenced later decisions.

- [ ] **5. Run the pilot.** In [scripts/evaluate.py](scripts/evaluate.py), add a scripted path that runs without PPO. Leave the training gate in [research.py](pit_scout/research.py) intact. Use five matched development sequences on [existing layouts](scenes/layouts.json), 120 simulated seconds each. Pass when `results/` contains 20 scores, one per agent and sequence.

- [ ] **6. Review the results.** In [RESEARCH.md](RESEARCH.md#todo-07--interpretation-and-data), compare B with A for memory and D with B for added exploration. Check D against A overall. Trace one incidental sighting to a later decision, or record that you found no such case.

Run `python -m pytest -q` from the project root in the roborecover environment after each code change.

**Stop here for the pilot.** Leave PPO, reward shaping, procedural mazes, frequency sweeps, memory removal and formal statistics for later.
