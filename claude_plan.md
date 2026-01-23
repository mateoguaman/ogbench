# State-based Exploration with Rich Feedback: Implementation Plan

## Overview

Integrate Gemini Robotics-ER with the trained diffusion GCBC policy to implement Algorithm 1 from the LaTeX document. Gemini proposes goal conditionings, the diffusion policy executes rollouts, and Gemini evaluates outcomes to iteratively find good goals.

## Architecture

```
┌──────────────────┐     goal_xy      ┌──────────────────┐
│   Gemini-ER      │◄────────────────►│  Exploration     │
│  (Goal Proposal  │   feedback       │     Loop         │
│   & Feedback)    │                  │  (Algorithm 1)   │
└────────┬─────────┘                  └────────┬─────────┘
         │                                     │
    [y,x] pixels                          world (x,y)
         │                                     │
         ▼                                     ▼
┌──────────────────┐                  ┌──────────────────┐
│   Coordinate     │◄────────────────►│  Diffusion GCBC  │
│   Converter      │                  │     Policy       │
└──────────────────┘                  └────────┬─────────┘
                                               │
                                          actions
                                               │
                                               ▼
                                      ┌──────────────────┐
                                      │   AntMaze Env    │
                                      │  (29D state,     │
                                      │   64x64 render)  │
                                      └──────────────────┘
```

## New Files to Create

```
impls/
├── gemini_exploration/
│   ├── __init__.py
│   ├── gemini_client.py       # Gemini API wrapper
│   ├── coordinate_utils.py    # World <-> pixel conversion
│   ├── maze_visualizer.py     # Annotated rendering for Gemini
│   ├── memory.py              # Goal/feedback memory (R)
│   ├── exploration_loop.py    # Main Algorithm 1 implementation
│   └── prompts.py             # Prompt templates
└── run_gemini_exploration.py  # Entry point script
```

## Key Components

### 1. Coordinate Converter (`coordinate_utils.py`)
Converts between:
- **World coordinates**: (x, y) floats used by policy and environment
- **Gemini pixel coordinates**: [y, x] integers in [0-1000] range

Large maze bounds: X ∈ [-4, 40], Y ∈ [-4, 28]

```python
class CoordinateConverter:
    def world_to_pixel(self, world_xy) -> Tuple[int, int]:  # Returns [y, x]
    def pixel_to_world(self, pixel_yx) -> Tuple[float, float]:  # Returns (x, y)
    def is_valid_goal(self, world_xy) -> bool:  # Check not in wall
```

### 2. Gemini Client (`gemini_client.py`)
Wraps Gemini Robotics-ER API:
- `propose_goal()`: Given maze image + memory, return new goal coordinates
- `evaluate_attempt()`: Given trajectory image, return (preference, feedback)
- JSON parsing with markdown fence handling

### 3. Maze Visualizer (`maze_visualizer.py`)
Creates annotated images for Gemini:
- Upscale 64x64 → 512x512 for better vision
- Draw goal markers (green), past goals (red), trajectory (blue)
- Top-down view from environment render

### 4. Memory (`memory.py`)
Stores attempt history (memory R from Algorithm 1):
```python
@dataclass
class MemoryEntry:
    goal_xy: Tuple[float, float]
    preference: int  # 0=failure, 1=success
    feedback: str
    distance_achieved: float
    steps_taken: int
```

### 5. Exploration Loop (`exploration_loop.py`)
Main algorithm implementation:

```python
def __init__(self, ..., replan_frequency=8):
    # replan_frequency: 1 = single action, 8 = default, 16 = full horizon
    self.replan_frequency = replan_frequency

def run(self, task_id: int):
    # Initial goal from pre-defined task
    task_info = env.unwrapped.task_infos[task_id - 1]
    target_goal = task_info['goal_xy']  # The ultimate target
    goal = target_goal  # Start by trying to reach target directly
    best_goal = goal

    for t in range(T):
        # Reset to task's initial position and run rollout
        obs, info = env.reset(options={'task_id': task_id})
        final_obs, trajectory, steps = run_rollout(goal, horizon=H)

        # Get feedback from Gemini
        preference, feedback = compare(final_obs, goal, trajectory)

        # Update memory
        memory.add(MemoryEntry(goal, preference, feedback, ...))

        if preference == 1:  # Success
            best_goal = goal
            memory.clear()

        # Gemini proposes next goal (subgoal toward target)
        goal = gemini_propose_goal(target_goal, best_goal, memory)

    return best_goal
```

**Replan frequency options:**
- `replan_frequency=1`: Single action per step (most reactive)
- `replan_frequency=8`: Execute 8 of 16 predicted actions (recommended)
- `replan_frequency=16`: Full horizon open-loop (fastest)

### 6. Rollout Execution
- Load trained diffusion GCBC checkpoint
- Set custom goal via `env.unwrapped.set_goal(goal_xy=np.array([x, y]))`
- Execute policy for H steps (e.g., 200)
- Policy outputs 16-step horizon, execute first 8 actions before replanning
- Track trajectory positions for visualization

## Gemini Prompts

**Goal Proposal:**
```
You are helping a quadruped robot navigate a maze. The image shows:
- Top-down maze view with gray walls and open corridors
- Green marker: best goal so far
- Red markers: previously attempted goals

Previous attempts summary:
{memory_formatted}

Propose a new goal that:
1. Is in an open corridor (not a wall)
2. Explores new areas based on past failures

Return JSON: {"point": [y, x], "reasoning": "..."}
```

**Feedback Evaluation:**
```
Evaluate this navigation attempt:
- Blue trajectory shows robot path
- Green circle: target goal
- Distance to goal: {distance} units (success < 0.5)

Return JSON: {"preference": 0|1, "feedback": "analysis..."}
```

## Pre-defined Task Goals

The large maze has 5 pre-defined tasks that can be used as target goals:

| Task | Start (i,j) | Goal (i,j) | Goal XY (approx) |
|------|-------------|------------|------------------|
| 1 | (1,1) | (7,10) | (36, 24) |
| 2 | (5,4) | (7,1) | (0, 24) |
| 3 | (7,4) | (1,10) | (36, 0) |
| 4 | (3,8) | (5,4) | (12, 16) |
| 5 | (1,1) | (5,4) | (12, 16) |

Access via: `env.unwrapped.task_infos[task_id - 1]['goal_xy']`

## Entry Point Usage

```bash
python impls/run_gemini_exploration.py \
    --checkpoint_path="exp/OGBench/*/params_500000.pkl" \
    --checkpoint_epoch=500000 \
    --env_name=antmaze-large-navigate-v0 \
    --task_id=1 \
    --outer_iterations=20 \
    --rollout_horizon=200 \
    --replan_frequency=8 \
    --api_key=$GOOGLE_API_KEY
```

## Critical Files to Modify/Reference

| File | Purpose |
|------|---------|
| `impls/agents/diffusion_gcbc.py:150-253` | `sample_actions()` method for inference |
| `impls/utils/flax_utils.py:199-221` | `restore_agent()` for loading checkpoints |
| `impls/utils/evaluation.py:39-134` | Rollout pattern reference |
| `ogbench/locomaze/maze.py:492-501` | `set_goal()` method |
| `ogbench/locomaze/maze.py:552-567` | Coordinate conversion functions |

## Verification Strategy

1. **Unit test coordinate conversion**: Round-trip world→pixel→world
2. **Visual verification**: Save annotated images, manually inspect marker positions
3. **Single iteration test**: Run one loop iteration, verify rollout and Gemini call
4. **End-to-end smoke test**: Run 3-5 iterations with real Gemini API

## Implementation Order

1. `coordinate_utils.py` - Coordinate conversion (can test independently)
2. `memory.py` - Memory data structures
3. `maze_visualizer.py` - Rendering with annotations
4. `gemini_client.py` - API wrapper with parsing
5. `prompts.py` - Prompt templates
6. `exploration_loop.py` - Main algorithm
7. `run_gemini_exploration.py` - Entry point
8. Integration testing

---

# Implementation Status: COMPLETE

## Files Created

All planned files have been implemented:

```
impls/
├── gemini_exploration/
│   ├── __init__.py           # Package exports (47 lines)
│   ├── coordinate_utils.py   # World <-> pixel conversion (197 lines)
│   ├── memory.py             # Goal/feedback memory structures (158 lines)
│   ├── maze_visualizer.py    # Annotated rendering for Gemini (287 lines)
│   ├── gemini_client.py      # Gemini API wrapper (282 lines)
│   ├── prompts.py            # Prompt templates (144 lines)
│   └── exploration_loop.py   # Main Algorithm 1 implementation (420 lines)
└── run_gemini_exploration.py # Entry point script (304 lines)
```

Total: ~1,839 lines of code

## Key Implementation Details

### Environment Creation
Uses `ogbench.make_env_and_datasets()` as required by OGBench (not `gymnasium.make`):
```python
env = ogbench.make_env_and_datasets(
    'antmaze-large-navigate-v0',
    env_only=True,
    render_mode='rgb_array'
)
```

### Render Size
- Environment renders at **200x200** (not 64x64 as originally noted)
- Visualizer upscales to **512x512** for Gemini

### Coordinate System
- World: X ∈ [-4, 40], Y ∈ [-4, 28]
- Pixel: [y, x] in [0, 1000] range for Gemini
- Y-axis is flipped between world and image coordinates

### Mock Client for Testing
A `MockGeminiClient` is provided for testing without API calls:
```python
from gemini_exploration import create_client
client = create_client(use_mock=True, converter=converter)
```

## Usage

### Setup Environment
```bash
cd /path/to/ogbench
uv venv .venv
source .venv/bin/activate
uv pip install -e .
uv pip install Pillow google-genai jax flax optax ml_collections
```

### Run with Real Gemini API
```bash
cd impls
python run_gemini_exploration.py \
    --checkpoint_path="exp/OGBench/*/params_500000.pkl" \
    --checkpoint_epoch=500000 \
    --env_name=antmaze-large-navigate-v0 \
    --task_id=1 \
    --outer_iterations=20 \
    --rollout_horizon=200 \
    --replan_frequency=8 \
    --api_key=$GOOGLE_API_KEY
```

### Run with Mock Client (Testing)
```bash
python run_gemini_exploration.py \
    --checkpoint_path="exp/OGBench/*/params_500000.pkl" \
    --checkpoint_epoch=500000 \
    --env_name=antmaze-large-navigate-v0 \
    --task_id=1 \
    --outer_iterations=5 \
    --use_mock
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint_path` | required | Glob pattern to checkpoint directory |
| `--checkpoint_epoch` | required | Epoch number of checkpoint |
| `--env_name` | `antmaze-large-navigate-v0` | OGBench dataset/env name |
| `--task_id` | `1` | Task ID (1-5) |
| `--outer_iterations` | `20` | Number of exploration iterations |
| `--rollout_horizon` | `200` | Max steps per rollout |
| `--replan_frequency` | `8` | Actions before replanning |
| `--success_threshold` | `0.5` | Distance for success |
| `--api_key` | env var | Google API key |
| `--model_name` | `gemini-2.0-flash` | Gemini model |
| `--use_mock` | `False` | Use mock client |
| `--output_dir` | `exploration_output` | Output directory |
| `--save_images` | `True` | Save visualization images |
| `--verbose` | `True` | Print progress |
| `--seed` | `0` | Random seed |

## Output Structure

```
exploration_output/
├── final_state.json          # Final exploration state
├── iter_000/
│   ├── metadata.json         # Iteration results
│   ├── proposal.png          # Goal proposal image
│   └── evaluation.png        # Trajectory evaluation image
├── iter_001/
│   └── ...
└── ...
```

### metadata.json Example
```json
{
  "iteration": 0,
  "goal_xy": [36.0, 24.0],
  "final_position": [0.53, 0.36],
  "distance_to_goal": 42.62,
  "total_steps": 50,
  "success": false,
  "preference": 0,
  "feedback": "Robot did not reach the goal..."
}
```

## Programmatic Usage

```python
import ogbench
from gemini_exploration import (
    ExplorationLoop,
    ExplorationConfig,
    create_exploration_loop,
    create_client,
)

# Create environment
env = ogbench.make_env_and_datasets(
    'antmaze-large-navigate-v0',
    env_only=True,
    render_mode='rgb_array'
)

# Load your trained agent
agent = load_your_agent(...)

# Configure exploration
config = ExplorationConfig(
    outer_iterations=20,
    rollout_horizon=200,
    replan_frequency=8,
    success_threshold=0.5,
    save_images=True,
    output_dir='exploration_output',
    verbose=True,
)

# Create and run exploration loop
exploration = create_exploration_loop(
    env=env,
    agent=agent,
    api_key='your-api-key',
    model_name='gemini-2.0-flash',
    config=config,
)

results = exploration.run(task_id=1)
print(f"Best distance achieved: {results['best_distance']:.2f}")
```

## Verification Tests Passed

1. **Coordinate conversion**: Round-trip world→pixel→world ✓
2. **Memory data structures**: Add, format, serialize ✓
3. **Maze visualization**: Create annotated images ✓
4. **Mock Gemini client**: Goal proposal and evaluation ✓
5. **End-to-end loop**: Full iteration with mock agent ✓
6. **Output files**: Images and JSON metadata saved ✓

## Dependencies

Required packages (in addition to OGBench):
- `Pillow` - Image manipulation
- `google-genai` - Gemini API client
- `jax`, `flax`, `optax` - ML framework (for loading trained agents)
- `ml_collections` - Config handling
