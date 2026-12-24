# PIT Scout | Your research tasks

**Start with 1.** Use the existing map and Stable-Baselines3 DQN. The simulator, replay buffer, optimizer, session resets and matched evaluation loop are already provided. Keep the camera, robot and tasks consistent across projects.

## Project 1 | Does remembered spatial knowledge improve decisions?

### 1. Design the robot's belief state (TODO-01)

Open [memory.py](pit_scout/memory.py) and [perception.py](pit_scout/perception.py). Write your representation in [research.py](pit_scout/research.py) using `observation_space()` and `encode(public, beliefs)`.

- [ ] **Visibility.** Sketch what the robot knows on the screen layout before inspection, after seeing the blue block and after moving it. Decide how to distinguish a visible empty cell from an unseen or occluded cell. The detector currently returns positive red and blue detections only. Until you have wrist-image evidence of empty space, keep missing cells unknown.
- [ ] **Motion.** Review `Memories.moved()`. It marks immediate neighbors uncertain and assumes the destination is estimated. Decide what sensory evidence confirms or contradicts that estimate. Trace a failed grasp and a successful move. Two visually identical blue blocks cannot be identified by simulator ID.
- [ ] **Policy inputs.** Decide how to represent the current assignment, current detections, map contents and confidence. Include the delivery and removal zones. Decide which viewpoint or action history matters. Handle an empty first view and a finished queue. Never encode the group, layout, future tasks or simulator coordinates.
- [ ] **Check understanding.** Compare the same wrist view with and without a remembered target. Both encodings must fit the same Gym Box. Only evidence available to the agent should differ. Verify that losing sight of the target preserves its last known location and that a contradictory sighting corrects it.

**Stop here first.** Explain how your representation lets the policy choose between looking again, reporting a remembered location and moving an obstruction. [Memory tests](tests/test_memory.py) show what is already implemented.

### 2. Choose the decisions (TODO-02)

- [ ] In [research.py](pit_scout/research.py), define `action_count`, `dispatch` and `horizon`. Decide how DQN selects viewpoints, objects, location reports, color reports and skips. Specify what happens when a requested pick is invisible. Check that an agent cannot exploit repeated zero-time reports. See [Session.execute](pit_scout/environment.py) for the available commands.

### 3. Define learning feedback (TODO-03)

- [ ] In [reward.py](pit_scout/reward.py), compare a direct success, a longer search that helps a future task, a wrong guess and a skip. Decide how elapsed simulation time and future benefit affect return. Keep the evaluation score fixed. Check whether the reward accidentally encourages guessing or endless inspection.

### 4. Construct a fair comparison (TODO-04)

- [ ] In [research.py](pit_scout/research.py), design `assignments(layout, seed)`. Include opportunities for incidental reuse and a control where prior knowledge cannot help. Use achievable tasks. The target is always red, so a correct color alone cannot demonstrate visual reasoning. Check that the same seed reproduces the queue and that it lasts the session.

### 5. Train one policy (TODO-06)

- [ ] In `training()` in [research.py](pit_scout/research.py), choose the DQN budget, seed, exploration schedule, discount and replay settings. Explain how delayed benefits survive discounting. Check performance with persistence both enabled and disabled before freezing the checkpoint. [train.py](scripts/train.py) handles CPU training.

### 6. Define curiosity and interpret the pilot (TODO-05 and TODO-07)

- [ ] In [baselines.py](pit_scout/baselines.py), decide how `explore` picks a useful off-objective action or declines when none is available. Compare its choices with the frozen policy's suggestions.
- [ ] In [RESEARCH.md](RESEARCH.md), compare B with A, D with B and D with A on matched sequences. Trace one later decision with and without the relevant belief. Distinguish a changed decision from a coincidental success. Report failures and uncertainty.

Remove each completed number from `PENDING` in research.py after its checks pass. Training needs 01, 02, 03, 04 and 06. Evaluation also needs 05. Interpretation follows the runs.

## Project 2 | Does a visual CNN add information?

- [ ] Choose wrist RGB or RGB-D and design a visual encoder to combine with the same map and task inputs. Compare against Project 1 on matched layouts. Test occlusion and visually ambiguous cases. Keep the structured map so perception is the main change.

## Project 3 | Can learned memory replace the map?

- [ ] Compare recurrent state against explicit memory with the same visual inputs. Decide when hidden state resets, how long sequences must be and how to test forgotten or stale information. Standard SB3 DQN has no recurrent state. Select a sequence-aware training method before starting this project.
