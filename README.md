# PIT Scout | Voxel Worlds

The [research plan](RESEARCH.md) investigates scheduled exploration and persistent spatial memory across tasks. The demo currently supports single-task manipulation. See [the checklist](HUMAN_TODOS.md) for the planned four-agent study.

Run from the repository root in PowerShell. Adjust the example paths for your Miniforge environment.

```powershell
Set-Location "$HOME\Projects\RoboRecover"
$py = "$HOME\miniforge3\envs\roborecover\python.exe"
$env:PATH = "$(Split-Path $py)\Library\bin;$env:PATH"
& $py -m scripts.demo
```

Enter one command per line in PowerShell. The viewer stays on the single wrist camera throughout inspection and manipulation. View numbers move the arm. The default screen fixture accepts this sequence.

```text
view 0
move 2 1
view 0
retrieve 2 0
stop
```

Other commands include `view 1`, `view 2` and `wait`. Each pick requires a fresh detection. Use zero-based X then Y. The manual parser rejects invalid requests. The learned action mapping remains open.

```powershell
& $py -m scripts.demo --scripted
& $py -m scripts.demo --scripted --headless
& $py -m scripts.demo --layout edge
& $py -m pytest -q
```

On edge try view 0 then view 2. The scripted sequence is a fixed smoke test for screen only. Each run creates a timestamped results directory with RGB and metric depth arrays in eye*.npz, actions.jsonl and episode.json. Seconds measure simulated time. Moved counts obstructions in removal zones. Delivery checks a 12 mm horizontal centre tolerance and centre height below 25 mm. Manual reward and unnecessary counts are null pending human definitions. An unsuccessful stop records a reason. Inspect camera records with NumPy, for example `np.load(path)['rgb']`.

## Sequential assignments

Use the Python API for a finite sequence. The CLI demo still accepts manual
commands without a task queue. The output directory must be new.

```python
from pit_scout.environment import Session

tasks = [
    {"type": "observe", "object": "target", "attribute": "color"},
    {"type": "retrieve", "object": "target"},
    {"type": "find", "object": "target"},
]
s = Session("screen", "results/example", tasks=tasks, budget=120)
try:
    for command in ("view 0", "move 2 1", "view 0", "observe red",
                    "view 0", "retrieve 2 0", "find delivery"):
        print(command, s.execute(command), s.public()["current_task"])
    print(s.stats["score"])  # 3
finally:
    s.close()
```

Each true return marks one completed assignment. Only current-task frames
and commands are public. Find accepts a grid location such as `find 2 0`,
`find delivery` or `find removal 0`. Observation needs a detection during
that assignment and a color report. The single target is red. Blue blocks
use zero-based layout names such as `movable:0` for find and observe.
They have no individually distinguishing visual markers.

A failed move or retrieval counts once per executed placement command.
Delivery requires one continuous second inside the zone after withdrawal.
A third failed placement, third incorrect report or `skip` ends the task
without scoring. Skipping costs three seconds. The optional budget uses
simulation seconds. Reports themselves consume no physics time.

## Agent memory

Create one map per agent. Use `persistent=False` for A and C, and
`persistent=True` for B and D. Passing the map to Session connects
inspection, manipulation and reset events automatically.

```python
from pit_scout.memory import Memories
from pit_scout.environment import Session

memory = Memories(persistent=True)
s = Session("screen", "results/memory-example", memory=memory)
try:
    s.execute("view 0")
    print(memory.recall((2, 1)))  # observed movable block
    print(memory.locate("movable"))  # all matching locations
finally:
    s.close()
```

Missing cells are unknown. A move makes the source and its immediate
grid neighbors uncertain and the commanded destination estimated.
Use `locate("target", include_uncertain=True)` to include stale sightings.
The map keeps no images or command history. It accepts (x, y, level)
keys for future use. Today's camera and controller use a single layer.

## Scene design

Edit scenes/world.json in metres and degrees. Origin is cell (0,0). Spacing applies along world X and Y. Views specify the tool centre. Lens position is local to the upstream wrist_camera module, 0.3 mm beyond the lens rim. Green marks delivery and amber marks removal. Layouts in scenes/layouts.json have one target, zero to two movable blocks and fixed obstacles. Seeded generation samples the named split with replacement. Three training layouts and one held-out layout are a tiny engineering catalog. Expand it before drawing general conclusions.

Validation checks occupancy, calibrated dimensions, spacing, endpoint IK and a fixed-block sightline to the target top after removal. It cannot prove contact success or every intermediate clearance. Add a rendered retrieval test for each new layout. Recheck occlusion after changing calibration. Narrow blocks, high piles and arbitrary clutter require new grip and motion validation.

## Model and assumptions

[TheRobotStudio SO-ARM100, Simulation/SO101](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) at 141aea7bcac2744d92998e30268c413202a56f96. Upstream XML and STL files are in assets with the upstream Apache 2.0 LICENSE. Runtime changes in simulation.py add a camera, lighting, tabletop and fingertip collision boxes. Robot mesh collisions are disabled, so links can pass through clutter. Position actuators follow vertical analytic IK with robot bias compensation. The pads pinch free bodies through friction. No weld, object pose assignment or assisted pickup is used. The official so101_new_calib_camera.xml includes the mount and UVC module meshes. Their collisions are disabled. The 88 degree vertical field of view is an estimate. Policy frames are recorded only at inspections. This is simulation validation only.

Tested with MuJoCo 4.2.0, Gymnasium 1.4.0, PyTorch 2.16.0+cpu, SB3 2.9.2 and pytest 9.2.0. Headless still requires an OpenGL context.

## Shared DQN experiment

Start with [the research checklist](HUMAN_TODOS.md). Training and evaluation
are gated until the research functions are implemented. The scripted demo
and memory example work independently. No learned checkpoint ships here.

After completing the relevant gates, run these from the repository root.
The five example seeds illustrate the CLI. Verify category coverage in your
assignment design before treating them as pilot sequences.

```powershell
& $py -m scripts.train
& $py -m scripts.evaluate 1 2 3 4 5 --split train --interval 4
```

Training saves results/dqn.zip. Evaluation writes results/comparison-train
with comparison.jsonl and per-run choices, commands and rewards. Use
--split eval only for held-out work. Archive prior output directories
before repeating runs. The four groups share one frozen checkpoint.
