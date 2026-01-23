"""Main exploration loop implementing Algorithm 1.

This module implements the state-based exploration with rich feedback algorithm,
integrating Gemini for goal proposal and feedback with the diffusion GCBC policy.
"""

import numpy as np
import jax
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path
import json
import time

from .coordinate_utils import CoordinateConverter, create_converter_for_env
from .memory import ExplorationMemory, MemoryEntry, ExplorationState
from .maze_visualizer import MazeVisualizer
from .gemini_client import GeminiClient, create_client


@dataclass
class RolloutResult:
    """Result from a single rollout."""

    final_observation: np.ndarray
    final_position: Tuple[float, float]
    trajectory_positions: np.ndarray  # (steps, 2) array of (x, y)
    total_steps: int
    distance_to_goal: float
    success: bool  # Distance < threshold


@dataclass
class ExplorationConfig:
    """Configuration for the exploration loop."""

    outer_iterations: int = 20
    rollout_horizon: int = 200
    replan_frequency: int = 8  # Execute this many actions before replanning
    success_threshold: float = 0.5
    save_images: bool = True
    output_dir: str = "exploration_output"
    verbose: bool = True


class ExplorationLoop:
    """Main exploration loop implementing Algorithm 1."""

    def __init__(
        self,
        env,
        agent,
        gemini_client: GeminiClient,
        config: ExplorationConfig,
        seed: int = 0,
    ):
        """Initialize the exploration loop.

        Args:
            env: Gym environment (antmaze)
            agent: Trained diffusion GCBC agent
            gemini_client: Gemini API client
            config: Exploration configuration
            seed: Random seed
        """
        self.env = env
        self.agent = agent
        self.gemini_client = gemini_client
        self.config = config
        self.seed = seed

        # Create coordinate converter from environment
        self.converter = create_converter_for_env(env)

        # Update gemini client with converter
        self.gemini_client.converter = self.converter

        # Create visualizer
        self.visualizer = MazeVisualizer(
            converter=self.converter,
            output_size=512,
            input_size=64,
        )

        # Initialize memory
        self.memory = ExplorationMemory()

        # Setup output directory
        self.output_dir = Path(config.output_dir)
        if config.save_images:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        # RNG for action sampling
        self.rng = jax.random.PRNGKey(seed)

    def _get_agent_position(self, observation: np.ndarray) -> Tuple[float, float]:
        """Extract agent (x, y) position from observation.

        Args:
            observation: Environment observation (29D for antmaze)

        Returns:
            (x, y) position
        """
        # First two dimensions are (x, y) position
        return (float(observation[0]), float(observation[1]))

    def _create_goal_observation(
        self, goal_xy: Tuple[float, float]
    ) -> np.ndarray:
        """Create goal observation array for the policy.

        Args:
            goal_xy: (x, y) goal position

        Returns:
            Goal observation array
        """
        # Goal is just (x, y) for GCBC policy
        return np.array(goal_xy, dtype=np.float32)

    def run_rollout(
        self,
        goal_xy: Tuple[float, float],
        task_id: int,
    ) -> RolloutResult:
        """Execute a rollout with the policy toward a goal.

        Args:
            goal_xy: Target goal (x, y)
            task_id: Task ID for environment reset

        Returns:
            RolloutResult containing trajectory and outcome
        """
        # Reset environment to task's initial position
        observation, info = self.env.reset(options={"task_id": task_id})

        # Set custom goal
        self.env.unwrapped.set_goal(goal_xy=np.array(goal_xy))

        # Create goal observation
        goal_obs = self._create_goal_observation(goal_xy)

        # Track trajectory
        trajectory_positions = [self._get_agent_position(observation)]

        # Run rollout
        total_steps = 0
        done = False
        horizon = self.config.rollout_horizon
        replan_freq = self.config.replan_frequency

        while not done and total_steps < horizon:
            # Sample action(s) from policy
            self.rng, sample_rng = jax.random.split(self.rng)

            # Get action prediction
            action = self.agent.sample_actions(
                observations=observation,
                goals=goal_obs,
                seed=sample_rng,
            )
            action = np.array(action)

            # Clip action to valid range
            action = np.clip(action, -1.0, 1.0)

            # Execute action
            observation, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            total_steps += 1

            # Record position
            pos = self._get_agent_position(observation)
            trajectory_positions.append(pos)

        # Convert trajectory to numpy array
        trajectory_positions = np.array(trajectory_positions)

        # Compute final distance to goal
        final_pos = self._get_agent_position(observation)
        distance = np.sqrt(
            (final_pos[0] - goal_xy[0]) ** 2 + (final_pos[1] - goal_xy[1]) ** 2
        )

        return RolloutResult(
            final_observation=observation,
            final_position=final_pos,
            trajectory_positions=trajectory_positions,
            total_steps=total_steps,
            distance_to_goal=distance,
            success=distance < self.config.success_threshold,
        )

    def _get_base_render(self) -> np.ndarray:
        """Get base maze render from environment.

        Returns:
            Rendered image as numpy array
        """
        return self.env.render()

    def _save_iteration_data(
        self,
        iteration: int,
        goal_xy: Tuple[float, float],
        result: RolloutResult,
        preference: int,
        feedback: str,
        proposal_image=None,
        eval_image=None,
    ):
        """Save iteration data and images.

        Args:
            iteration: Current iteration number
            goal_xy: Goal attempted
            result: Rollout result
            preference: Gemini preference (0 or 1)
            feedback: Gemini feedback text
            proposal_image: Goal proposal image
            eval_image: Evaluation image
        """
        if not self.config.save_images:
            return

        iter_dir = self.output_dir / f"iter_{iteration:03d}"
        iter_dir.mkdir(exist_ok=True)

        # Save images
        if proposal_image is not None:
            self.visualizer.save_image(
                proposal_image, str(iter_dir / "proposal.png")
            )

        if eval_image is not None:
            self.visualizer.save_image(eval_image, str(iter_dir / "evaluation.png"))

        # Save metadata (convert numpy types to native Python types)
        metadata = {
            "iteration": int(iteration),
            "goal_xy": [float(x) for x in goal_xy],
            "final_position": [float(x) for x in result.final_position],
            "distance_to_goal": float(result.distance_to_goal),
            "total_steps": int(result.total_steps),
            "success": bool(result.success),
            "preference": int(preference),
            "feedback": str(feedback),
        }

        with open(iter_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    def run(self, task_id: int) -> Dict[str, Any]:
        """Run the exploration loop for a task.

        Args:
            task_id: Task ID (1-indexed)

        Returns:
            Dictionary with exploration results
        """
        # Get task info
        task_info = self.env.unwrapped.task_infos[task_id - 1]
        target_goal = tuple(task_info["goal_xy"])
        init_xy = tuple(task_info["init_xy"])

        if self.config.verbose:
            print(f"Starting exploration for task {task_id}")
            print(f"  Target goal: {target_goal}")
            print(f"  Initial position: {init_xy}")

        # Initialize
        goal = target_goal  # Start by trying to reach target directly
        best_goal = goal
        best_distance = float("inf")

        results_history = []

        for t in range(self.config.outer_iterations):
            if self.config.verbose:
                print(f"\n--- Iteration {t + 1}/{self.config.outer_iterations} ---")
                print(f"  Current goal: ({goal[0]:.2f}, {goal[1]:.2f})")

            # Run rollout
            start_time = time.time()
            result = self.run_rollout(goal, task_id)
            rollout_time = time.time() - start_time

            if self.config.verbose:
                print(f"  Rollout completed in {rollout_time:.2f}s")
                print(f"  Final position: ({result.final_position[0]:.2f}, {result.final_position[1]:.2f})")
                print(f"  Distance to goal: {result.distance_to_goal:.3f}")
                print(f"  Steps: {result.total_steps}")

            # Get base render for visualization
            base_render = self._get_base_render()

            # Create evaluation image
            eval_image = self.visualizer.create_evaluation_image(
                base_render=base_render,
                goal=goal,
                trajectory=result.trajectory_positions,
                final_position=result.final_position,
            )

            # Get feedback from Gemini
            preference, feedback = self.gemini_client.evaluate_attempt(
                trajectory_image=eval_image,
                distance_to_goal=result.distance_to_goal,
                steps_taken=result.total_steps,
            )

            if self.config.verbose:
                print(f"  Gemini preference: {preference}")
                print(f"  Feedback: {feedback}")

            # Update memory
            entry = MemoryEntry(
                goal_xy=goal,
                preference=preference,
                feedback=feedback,
                distance_achieved=result.distance_to_goal,
                steps_taken=result.total_steps,
                trajectory_positions=result.trajectory_positions,
                iteration=t,
            )
            self.memory.add(entry)

            # Track best goal
            if result.distance_to_goal < best_distance:
                best_distance = result.distance_to_goal
                best_goal = goal

            # Check for success
            if preference == 1 or result.success:
                if self.config.verbose:
                    print(f"  SUCCESS! Reached goal.")
                best_goal = goal
                self.memory.clear()  # Clear memory on success

                # If we reached the target, we're done
                target_dist = np.sqrt(
                    (result.final_position[0] - target_goal[0]) ** 2
                    + (result.final_position[1] - target_goal[1]) ** 2
                )
                if target_dist < self.config.success_threshold:
                    if self.config.verbose:
                        print(f"\n=== TARGET REACHED! ===")
                    results_history.append({
                        "iteration": t,
                        "goal": goal,
                        "result": result,
                        "preference": preference,
                        "feedback": feedback,
                    })
                    break

            # Get past goals for visualization
            past_goals = [
                (e.goal_xy, e.preference == 1) for e in self.memory.entries
            ]

            # Create proposal image
            proposal_image = self.visualizer.create_proposal_image(
                base_render=base_render,
                target_goal=target_goal,
                best_goal=best_goal,
                past_goals=past_goals[:-1] if past_goals else None,  # Exclude current
                agent_position=init_xy,
            )

            # Save iteration data
            self._save_iteration_data(
                iteration=t,
                goal_xy=goal,
                result=result,
                preference=preference,
                feedback=feedback,
                proposal_image=proposal_image,
                eval_image=eval_image,
            )

            # Get next goal from Gemini
            memory_summary = self.memory.format_for_prompt()
            try:
                new_goal, reasoning = self.gemini_client.propose_goal(
                    maze_image=proposal_image,
                    memory_summary=memory_summary,
                )

                # Validate goal is in valid area
                if self.converter.is_valid_goal(new_goal):
                    goal = new_goal
                    if self.config.verbose:
                        print(f"  New goal proposed: ({goal[0]:.2f}, {goal[1]:.2f})")
                        print(f"  Reasoning: {reasoning}")
                else:
                    if self.config.verbose:
                        print(f"  Proposed goal invalid, keeping current: {goal}")

            except Exception as e:
                if self.config.verbose:
                    print(f"  Error getting new goal: {e}")
                # Keep current goal on error

            results_history.append({
                "iteration": t,
                "goal": goal,
                "result": result,
                "preference": preference,
                "feedback": feedback,
            })

        # Save final state
        final_state = ExplorationState(
            target_goal_xy=target_goal,
            best_goal_xy=best_goal,
            current_goal_xy=goal,
            iteration=len(results_history),
            memory=self.memory,
            task_id=task_id,
        )

        if self.config.save_images:
            with open(self.output_dir / "final_state.json", "w") as f:
                json.dump(final_state.to_dict(), f, indent=2)

        return {
            "task_id": task_id,
            "target_goal": target_goal,
            "best_goal": best_goal,
            "best_distance": best_distance,
            "total_iterations": len(results_history),
            "final_state": final_state,
            "history": results_history,
        }


def create_exploration_loop(
    env,
    agent,
    api_key: Optional[str] = None,
    model_name: str = "gemini-2.0-flash",
    use_mock: bool = False,
    config: Optional[ExplorationConfig] = None,
    seed: int = 0,
) -> ExplorationLoop:
    """Factory function to create an exploration loop.

    Args:
        env: Gym environment
        agent: Trained agent
        api_key: Google API key
        model_name: Gemini model name
        use_mock: Use mock client for testing
        config: Exploration configuration
        seed: Random seed

    Returns:
        ExplorationLoop instance
    """
    if config is None:
        config = ExplorationConfig()

    # Create coordinate converter
    converter = create_converter_for_env(env)

    # Create Gemini client
    gemini_client = create_client(
        api_key=api_key,
        model_name=model_name,
        converter=converter,
        use_mock=use_mock,
    )

    return ExplorationLoop(
        env=env,
        agent=agent,
        gemini_client=gemini_client,
        config=config,
        seed=seed,
    )
