"""Prompt templates for Gemini Robotics-ER interaction.

This module contains the prompt templates used for:
- Goal proposal: Asking Gemini to suggest new goal positions
- Trajectory evaluation: Asking Gemini to assess attempt outcomes
"""

GOAL_PROPOSAL_SYSTEM = """You are an expert robot navigation planner helping a quadruped robot navigate through a maze. Your task is to propose intermediate goal positions that will help the robot reach its ultimate target.

The robot uses a learned policy that can navigate to nearby goals but may struggle with long-distance navigation that requires going around obstacles. Your job is to identify good intermediate waypoints that guide the robot through the maze structure.

When analyzing the maze image:
1. Identify open corridors (passable areas) vs walls (gray blocks)
2. Consider the path the robot needs to take from its current position to the target
3. Propose goals that are reachable and make progress toward the target
4. Learn from previous failed attempts - avoid goals that led to dead ends

Return your response as valid JSON only, no other text."""

GOAL_PROPOSAL_USER = """I need you to propose a new goal position for the robot to navigate to.

The image shows a top-down view of the maze with:
- Green circle: Best goal position so far (or starting area if first attempt)
- Orange circle: Ultimate target the robot needs to reach
- Red circles: Previously attempted goals that failed
- Yellow circle: Robot's starting position

{memory_section}

Based on the maze structure and previous attempts, propose a new intermediate goal that:
1. Is located in an open corridor (not inside a wall)
2. Makes progress toward the orange target
3. Avoids previously failed regions
4. Is reachable from the robot's starting position

Return ONLY a JSON object in this exact format:
{{"point": [y, x], "reasoning": "brief explanation of why this goal was chosen"}}

Where [y, x] are pixel coordinates in the range [0, 1000], with:
- y=0 at top, y=1000 at bottom
- x=0 at left, x=1000 at right"""

TRAJECTORY_EVALUATION_SYSTEM = """You are evaluating a robot's navigation attempt in a maze. Your task is to assess whether the robot successfully reached its goal and provide feedback that will help improve future attempts.

When evaluating:
1. Compare the robot's final position (end of blue trajectory) to the target goal (green circle)
2. Consider whether the robot made meaningful progress or got stuck
3. Analyze why the attempt may have failed (hit wall, went wrong direction, etc.)

Return your response as valid JSON only, no other text."""

TRAJECTORY_EVALUATION_USER = """Evaluate this robot navigation attempt.

The image shows:
- Blue line: The trajectory (path) the robot took
- Green circle: The target goal position
- The trajectory starts from the robot's initial position

Distance from final position to goal: {distance:.2f} units
Steps taken: {steps}
Success threshold: < 0.5 units

Determine if this attempt was successful (reached the goal) or failed (did not reach the goal).

Return ONLY a JSON object in this exact format:
{{"preference": 0 or 1, "feedback": "analysis of what happened and suggestions for improvement"}}

Where:
- preference: 1 if successful (robot reached goal), 0 if failed
- feedback: Brief analysis (1-2 sentences) of the attempt"""


def format_goal_proposal_prompt(
    memory_summary: str = "",
    include_memory: bool = True,
) -> str:
    """Format the goal proposal user prompt.

    Args:
        memory_summary: Formatted summary of previous attempts
        include_memory: Whether to include memory section

    Returns:
        Formatted prompt string
    """
    if include_memory and memory_summary:
        memory_section = f"Previous attempts:\n{memory_summary}"
    else:
        memory_section = "This is the first attempt - no previous history."

    return GOAL_PROPOSAL_USER.format(memory_section=memory_section)


def format_evaluation_prompt(
    distance: float,
    steps: int,
) -> str:
    """Format the trajectory evaluation user prompt.

    Args:
        distance: Distance from final position to goal
        steps: Number of steps taken

    Returns:
        Formatted prompt string
    """
    return TRAJECTORY_EVALUATION_USER.format(distance=distance, steps=steps)


SIMPLE_GOAL_PROPOSAL = """Look at this maze image. I need you to pick a goal location for the robot.

Green circle = best position so far
Orange circle = final target
Red circles = failed previous attempts
Yellow dot = robot start

Pick a new goal that:
1. Is in a corridor (gray areas are walls)
2. Moves toward the orange target
3. Avoids red failure points

Reply with JSON only: {{"point": [y, x], "reasoning": "why"}}
Coordinates are 0-1000 pixels, y=0 is top, x=0 is left."""


SIMPLE_EVALUATION = """Did the robot reach its goal?

Blue line = path taken
Green circle = goal
Distance to goal: {distance:.2f} (success if < 0.5)

Reply with JSON only: {{"preference": 0 or 1, "feedback": "brief analysis"}}
preference=1 means success, preference=0 means failure."""


def get_simple_prompts() -> dict:
    """Get simplified prompt versions for debugging/testing.

    Returns:
        Dictionary with 'proposal' and 'evaluation' keys
    """
    return {
        "proposal": SIMPLE_GOAL_PROPOSAL,
        "evaluation": SIMPLE_EVALUATION,
    }
