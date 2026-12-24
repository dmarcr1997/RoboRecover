# PIT Scout — Embodied Curiosity and Persistent Memory

## Research Question

Can incidental exploration and persistent spatial memory improve an
embodied agent's performance across sequential tasks in a partially
observable physical environment?

## Three projects sharing one simulator

| Project | Decision model | Research contrast |
|---|---|---|
| 1. Explicit memory | Stable-Baselines3 DQN with an MLP | Vary memory persistence and scheduled exploration at evaluation. |
| 2. Visual features | DQN with a wrist-image CNN and the explicit map | Test whether visual features add information beyond the structured representation. |
| 3. Learned memory | Visual encoder with recurrent state | Compare learned retention with the explicit map under occlusion and manipulation. |

Only Project 1 is in scope for the pilot. The simulation and spatial map
are implemented. The research interfaces are open and training is gated.

## Project 1 | Proposed small pilot

Can scheduled exploration help an agent with memory finish more tasks
than the same agent without scheduled exploration?

Train one CPU DQN with a fixed observation shape and a seeded 50/50
choice of memory persistence per training session. All groups retain
within-task knowledge. Freeze the same weights for A through D. Use
deterministic predictions and schedule external exploration only during
evaluation, so DQN replay contains actions the training policy executed.
The pilot counts every fourth decision across task boundaries, including
earlier scheduled actions. Record both proposed and executed actions.
These scheduling and sampling defaults can be revised before training.

Keep all four agents so the cost of exploration without memory is visible.
Use one duration (120 simulated seconds), one interval (N = 4 for C and D)
and five matched development sequences on existing validated layouts.
One sequence per category gives 20 runs. These are proposed pilot settings,
not final sample sizes. The broader design below is for follow-up work.

| Pilot question | What to check |
|---|---|
| Does the combined approach beat the task-focused baseline? | Compare D with A on correctly completed assignments per session. |
| Does exploration add value beyond memory alone? | Compare D with B on the same sequences. Use C versus A to see what exploration costs or gains without memory. |
| Did an incidental observation help later? | Trace a sighting to a later decision and its outcome. Distinguish observations made during ordinary work from scheduled exploration. |

Use the pilot to verify that knowledge can transfer between tasks and
that the logs explain what happened. Treat results as descriptive.
One sequence per category cannot show whether category differences repeat.

## Hypothesis

An embodied agent combining curiosity-driven exploration with
persistent memory will achieve a higher cumulative score on maze-based
finding and observation tasks than an agent focused solely on
completing its immediate objectives.

The proposed improvement is attributed to incidental environmental
knowledge acquired during exploration and retained for future tasks.

## Null Hypothesis

Curiosity-driven exploration combined with persistent memory does not
improve cumulative task performance compared to task-focused behavior.

## Research Objectives

- Investigate the benefits of curiosity-driven exploration.
- Evaluate persistent spatial memory in embodied agents.
- Investigate object permanence under visual occlusion.
- Determine whether incidental exploration provides measurable
  benefits across subsequent tasks.
- Quantify the trade-off between exploration overhead and long-term
  task efficiency.

## Experimental Environment

- Simulated SO-ARM robotic manipulator using MuJoCo.
- Wrist-mounted camera.
- Configurable voxel-based maze.
- Fixed and movable obstacles.
- Hidden target objects.
- Sequential finding, observation, and retrieval tasks.
- Partial observability through camera-based perception.

The environment persists between tasks within an experimental session,
allowing previously acquired knowledge to remain useful.

## Experimental Groups

| Agent | Curiosity | Persistent Memory |
|-------|-----------|-------------------|
| A     | No        | No                |
| B     | No        | Yes               |
| C     | Yes       | No                |
| D     | Yes       | Yes               |

Agent A serves as the primary task-focused baseline. Agents B and C
isolate the individual contributions of memory and curiosity.

## Curiosity Mechanism

Agents C and D perform an exploratory action unrelated to their current
objective every N actions. Test multiple intervals, using the same set
for both agents. Run separate conditions with N equal to 2, 4, 8 and 16.

Exploratory actions may include:

- Inspecting an unvisited viewpoint.
- Observing an unfamiliar region.
- Investigating an occluded area.
- Examining a previously unidentified object.

The initial implementation uses scheduled exploration rather than
a learned intrinsic motivation mechanism.

## Persistent Memory

Agents with persistent memory maintain an internal spatial
representation containing:

- Previously observed locations.
- Previously identified objects.
- Last known object positions.
- Known obstacles.
- Explored and unexplored regions.

| Event | Memory rule |
|---|---|
| Task transition | All agents can remember observations and actions within a task. A and C clear task memory at each transition. B and D carry spatial memory forward. The physical world persists for all four groups. |
| Occlusion | Retain the last known location until evidence suggests a change. Losing sight of an object alone does not invalidate its location. |
| Manipulation | Update the moved object's estimated location from actions and wrist-camera evidence. Mark potentially displaced neighbors as uncertain without consulting simulator poses. |
| Delivery | Delivered objects remain in the delivery area and can be subjects of later assignments. Their original cells may be out of date. |
| New session | Clear all agents' memories. |

## Independent Variables

- Session duration in simulated seconds.

- Presence of curiosity-driven exploration.
- Presence of persistent spatial memory.
- Exploration frequency.

## Dependent Variables

- Cumulative task score.
- Task completion rate.
- Total execution time.
- Number of exploratory actions.
- Number of repeated observations.
- Number of physical manipulations.
- Efficiency across successive tasks.

## Experimental Controls

- Identical maze layouts and task sequences.
- Identical robot capabilities and camera configurations.
- Equal simulated-time budgets across groups at each tested duration.
- Identical low-level control primitives.
- Consistent scoring across all experimental groups.
- Multiple random seeds.
- Held-out maze configurations for final evaluation.
- No privileged simulator information available to the policy.

Exploratory actions count toward the total resource budget.

## Session timing

| Decision | Protocol |
|---|---|
| Session duration | Test 30, 60, 120, 240 and 480 simulated seconds to measure when the benefits of exploration may outweigh its initial cost. |
| Clock | Measure elapsed MuJoCo simulation time from the start of the session across all tasks. Wall-clock delays do not consume the budget. |
| Deadline | Let an action already in progress finish and record its outcome. Award no point for completion after the deadline. Start no further actions. |

For example, with a 300-second budget, a delivery at exactly 300 seconds
counts. A retrieval started at 297 seconds and completed at 303 seconds
is logged as a late delivery and earns no point.

## Task sequencing

| Decision | Protocol |
|---|---|
| Task order | Test multiple sequence categories and mix in some random sequences. Record the category and seed so all four groups receive the same assignment order for each matched run. |
| Sequence length | Keep assigning tasks until the session deadline. There is no fixed task count. Faster agents may reach more assignments in the same sequence. |
| Agent knowledge | Reveal only the current assignment. Keep future assignments, the sequence category and generation seed hidden so agents cannot plan for specific future tasks. |

### Opportunities for knowledge reuse

Vary how much earlier knowledge can help later in the sequence. The
five categories each account for 20% of planned sequences.

| Category | Example |
|---|---|
| Independent | Ask about an object in a separate region that earlier inspections could not reveal. |
| Incidental | Ask about a block visible from an optional viewpoint during an unrelated search. |
| Manipulation-dependent | Ask for the current location of a block after an earlier assignment called for moving or delivering it. |
| Repeated | Ask for a new attribute of an object previously assigned for finding. |
| Random | Draw assignments without deliberately favoring or excluding reuse. |

Match opportunities across groups by generating the same assignments
before each run. Record actual sightings and moves separately. For example,
an optional viewpoint may reveal a future target to D even if A never
visits it. Both agents should still receive the same later assignment.

## Scoring

The primary score is the number of correctly completed assigned
tasks within a fixed execution-time budget.

Unsolicited discoveries do not directly increase the task score.
Their value must be demonstrated through improved performance on
subsequent assigned tasks.

Incorrect identifications and failed tasks are recorded separately.

### Task completion and failure

| Task or event | Rule |
|---|---|
| Find | Explicitly report the requested object's correct current location. A report from memory is valid without a new inspection. |
| Observe | Capture a wrist-camera image showing the requested object during the current assignment and correctly report the requested attribute. Both are required. |
| Retrieve | Deliver the correct object to the designated area, release it and verify that it remains there. |
| Incorrect identification | Record each error. The third incorrect identification on the same task ends that task with no point. |
| Failed manipulation | Track failed physical attempts separately from identification errors. Each consumes execution time and counts toward a separate per-task limit. |
| Voluntary skip | Award no point and charge 3 simulated seconds against the session budget before assigning another task. |

Delivery verification requires 1 continuous simulated second of stability
in the delivery area after release. Verification must finish by the
deadline to earn a point. The third failed manipulation on a task ends
that task with no point, independently of the identification error count.

## Experimental scale and reproducibility

| Decision | Protocol |
|---|---|
| Maze generation | Generate layouts procedurally and validate each before use. |
| Development and evaluation | Use disjoint, fixed sets of generation seeds. Record accepted layouts and check for duplicate layouts across sets, since different seeds can yield the same maze. |
| Pilot | Run a pilot on development layouts to estimate runtime and variability in paired score differences. Choose the final sample size before evaluating on held-out layouts. |
| Evidence | Assess both statistical significance and practical improvement in correctly completed tasks within the same time budget. |

Before final evaluation, specify the pilot and final sample sizes,
primary comparisons, statistical procedure, significance threshold
and minimum improvement worth the exploration cost.

## Incidental knowledge and follow-up analyses

For the pilot, record the task, action, observation source and object
for each incidental discovery. Link later decisions to the observations
they used. A later success alone does not establish that memory helped.

| Research choice | Scope |
|---|---|
| Discovery source | In the pilot, distinguish incidental discoveries during ordinary task execution from those during scheduled exploration. |
| Knowledge reuse | Track later relevance, memory retrieval, influence on a decision and task success as separate events. Review individual traces first. |
| Memory removal | In a secondary study, compare intact memory with removal of curiosity-derived memories and removal of an equal number of randomly selected memories. |
| Exploration efficiency | Later measure useful discoveries per exploratory action, time saved on later tasks, additional completions per exploration second and the fraction of incidental discoveries reused. Estimate savings and additional completions against matched controls. |
| Incorrect memories | Later count incorrect memories, trace the decisions they influenced and measure recovery costs. Keep ground-truth checks evaluator-only. |

## Expected Outcome

Curiosity introduces an immediate exploration cost but may produce
long-term performance improvements when paired with persistent memory.

It is expected that Agent D will achieve the highest cumulative
task score across sufficiently long task sequences.

This expectation is subject to experimental validation.

## TODO-07 | Interpretation and Data

Report paired evidence, failure cases, uncertainty and limits of generalization here after evaluation.

## Future Research

- Adaptive curiosity frequency.
- Learned intrinsic motivation.
- Resource-aware exploration.
- Memory confidence and decay.
- Dynamic environmental changes.
- Physical sim-to-real transfer using 3D-printed voxel environments.



