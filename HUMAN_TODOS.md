# PIT Scout research checklist

[RESEARCH.md](RESEARCH.md) defines the hypothesis, null hypothesis, four groups and primary score. The next milestone is a repeatable sequence of tasks in one persistent world. The existing demo verifies a single retrieval.

## 1. TODO-04 | Finish the protocol

- [x] Specify the prediction, A/B/C/D comparison and fixed-time scoring principle.
- [ ] In RESEARCH.md choose the session duration, clock, task order, sequence lengths and handling of actions that cross the deadline. Define what counts as finding, observing and retrieving, including incorrect identifications and failed attempts.
- [ ] Decide how later tasks refer to objects seen, moved or delivered earlier. Include cases where incidental knowledge could help and cases where it cannot.

**Check** that two readers score the same example session identically, including a discovery made before assignment.

## 2. TODO-02 | Separate tasks from sessions

- [ ] In pit_scout/environment.py and scenes/ define assignments and task transitions. Preserve the maze, moved objects and elapsed time between assignments. Reset the world only for a new independent session.
- [ ] In pit_scout/research.py define allowed decisions, invalid actions, reporting an observation and stopping. Decide when a task advances. Scout.step currently ends on delivery and horizon counts decisions.

**Check** that a two-task replay keeps a relocated block in place and spends one shared time budget. The same seed should restore the initial world on a fresh run.

## 3. TODO-01 | Define observations and spatial memory

- [ ] In pit_scout/research.py choose wrist-camera features, task information and within-task history available to all groups. Keep hidden identities, future assignments and simulator coordinates private.
- [ ] Define how B and D store observed objects, last known locations, obstacles and coverage. Distinguish occlusion from removal. Update or mark affected entries uncertain after manipulation.
- [ ] In pit_scout/environment.py prevent A and C from reconstructing prior tasks through Session.public() frame and command histories. Clear all memory between independent sessions.

**Check** with a sighting in task one followed by occlusion in task two. Only B and D should retain the sighting. Verify that moving the object invalidates its old location and a session reset clears it.

## 4. TODO-05 | Implement the four agents

Use pit_scout/baselines.py for the common task strategy and scheduled exploration.

| Agent | Exploration every N actions | Cross-task memory |
|---|---|---|
| A | No | No |
| B | No | Yes |
| C | Yes | No |
| D | Yes | Yes |

- [ ] Define an off-objective action, how to select one, when the N counter resets, what increments it and what happens if none is available. Ensure C can schedule exploration without retaining a spatial map across tasks.
- [ ] Log each action's purpose. Charge exploration against the same clock as goal-directed actions.

**Check** that paired runs use the same task logic, sensing and primitives. Verify the schedule on a hand-written trace crossing a task boundary.

## 5. TODO-03 | Score sessions and record costs

- [ ] In pit_scout/environment.py and scripts/evaluate.py count correctly completed assigned tasks within budget. Record unsolicited discoveries separately with no direct points. Track wrong identifications and failed tasks independently.
- [ ] Define completion-rate denominators, repeated observations and manipulation counts. Log time, exploratory actions and efficiency by task position. Link an incidental sighting to later use so the proposed mechanism can be examined.

**Check** that an early discovery scores zero, a later correct assignment scores once, and retries cannot double count. Reconcile session totals with action logs.

## 6. TODO-06 | Plan matched runs

- [ ] Record N values, seeds, held-out layouts, sequence generation and comparison criteria in RESEARCH.md. Expand the single held-out layout before generalizing.
- [ ] Adapt scripts/evaluate.py to run A through D without loading PPO. Give each group a fresh copy of the same initial world and assignments for each seed. Allow their physical changes to diverge within sessions.
- [ ] In pit_scout/research.py separate readiness checks for scheduled experiments from PPO. Update tests/test_scout.py to verify both gates.

**Check** that a small paired replay produces four traceable records with matching starting conditions and budgets. Keep held-out data out of tuning.

## 7. TODO-07 | Interpret the evidence

- [ ] In RESEARCH.md compare D with A, B with A, C with A and D with each single-factor group. Examine whether the exploration benefit differs with memory using (D - B) - (C - A).
- [ ] Report paired uncertainty, early costs, later savings, stale memories and failures. Check whether later successes actually used earlier discoveries. Discuss limits and evidence against the hypothesis.

**Check** that conclusions can be traced to recorded sessions and distinguish a score difference from evidence for the proposed mechanism.

## Deferred work

PPO training, reward shaping and learned curiosity are outside the first scheduled study. The existing training and evaluation scripts remain gated. Keep the legacy training(), reward() and unnecessary() stubs separate from the new study's completion criteria. Do not clear PENDING just to launch the current evaluator.
