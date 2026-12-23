# PIT Scout — Embodied Curiosity and Persistent Memory

## Research Question

Can incidental exploration and persistent spatial memory improve an
embodied agent's performance across sequential tasks in a partially
observable physical environment?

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

At a predefined interval of N actions, the agent performs an
exploratory action unrelated to its current objective.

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

Memory persists between tasks but resets between independent
experimental sessions. Memories affected by physical manipulation
must be updated or marked uncertain.

## Independent Variables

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
- Equal total action or execution-time budgets.
- Identical low-level control primitives.
- Consistent scoring across all experimental groups.
- Multiple random seeds.
- Held-out maze configurations for final evaluation.
- No privileged simulator information available to the policy.

Exploratory actions count toward the total resource budget.

## Scoring

The primary score is the number of correctly completed assigned
tasks within a fixed execution-time budget.

Unsolicited discoveries do not directly increase the task score.
Their value must be demonstrated through improved performance on
subsequent assigned tasks.

Incorrect identifications and failed tasks are recorded separately.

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



