"""Entry point for running Gemini-guided exploration.

This script loads a trained diffusion GCBC policy and runs the exploration
loop with Gemini providing goal proposals and feedback.

Usage:
    python impls/run_gemini_exploration.py \
        --checkpoint_path="exp/OGBench/*/params_500000.pkl" \
        --checkpoint_epoch=500000 \
        --env_name=antmaze-large-navigate-v0 \
        --task_id=1 \
        --outer_iterations=20 \
        --rollout_horizon=200 \
        --replan_frequency=8 \
        --api_key=$GOOGLE_API_KEY
"""

import os
import sys
import glob
import pickle
import argparse
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import flax
import gymnasium as gym

# Add impls to path
sys.path.insert(0, str(Path(__file__).parent))

from agents.diffusion_gcbc import DiffusionGCBCAgent
from utils.flax_utils import restore_agent, patch_jax_shaped_array
from gemini_exploration.exploration_loop import (
    ExplorationLoop,
    ExplorationConfig,
    create_exploration_loop,
)
from gemini_exploration.coordinate_utils import create_converter_for_env


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Gemini-guided exploration with diffusion GCBC"
    )

    # Checkpoint arguments
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path pattern to checkpoint directory (supports glob)",
    )
    parser.add_argument(
        "--checkpoint_epoch",
        type=int,
        required=True,
        help="Epoch number of the checkpoint to load",
    )

    # Environment arguments
    parser.add_argument(
        "--env_name",
        type=str,
        default="antmaze-large-navigate-v0",
        help="Environment name",
    )
    parser.add_argument(
        "--task_id",
        type=int,
        default=1,
        help="Task ID (1-indexed)",
    )

    # Exploration arguments
    parser.add_argument(
        "--outer_iterations",
        type=int,
        default=20,
        help="Number of outer loop iterations",
    )
    parser.add_argument(
        "--rollout_horizon",
        type=int,
        default=200,
        help="Maximum steps per rollout",
    )
    parser.add_argument(
        "--replan_frequency",
        type=int,
        default=8,
        help="Actions to execute before replanning (1=single, 8=default, 16=full)",
    )
    parser.add_argument(
        "--success_threshold",
        type=float,
        default=0.5,
        help="Distance threshold for success",
    )

    # API arguments
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="Google API key (or set GOOGLE_API_KEY env var)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="gemini-2.0-flash",
        help="Gemini model name",
    )
    parser.add_argument(
        "--use_mock",
        action="store_true",
        help="Use mock Gemini client for testing",
    )

    # Output arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        default="exploration_output",
        help="Directory for output files",
    )
    parser.add_argument(
        "--save_images",
        action="store_true",
        default=True,
        help="Save visualization images",
    )
    parser.add_argument(
        "--no_save_images",
        action="store_false",
        dest="save_images",
        help="Don't save visualization images",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print verbose output",
    )
    parser.add_argument(
        "--quiet",
        action="store_false",
        dest="verbose",
        help="Suppress verbose output",
    )

    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed",
    )

    return parser.parse_args()


def load_checkpoint(checkpoint_path: str, checkpoint_epoch: int):
    """Load checkpoint and extract config and agent state.

    Args:
        checkpoint_path: Glob pattern for checkpoint directory
        checkpoint_epoch: Epoch number

    Returns:
        Tuple of (config dict, agent state dict)
    """
    # Find checkpoint directory
    candidates = glob.glob(checkpoint_path)
    if len(candidates) == 0:
        raise FileNotFoundError(f"No checkpoint found matching: {checkpoint_path}")
    if len(candidates) > 1:
        print(f"Warning: Found {len(candidates)} candidates, using first: {candidates[0]}")

    checkpoint_dir = Path(candidates[0])

    # Load params file
    params_path = checkpoint_dir / f"params_{checkpoint_epoch}.pkl"
    if not params_path.exists():
        raise FileNotFoundError(f"Params file not found: {params_path}")

    print(f"Loading checkpoint from: {params_path}")

    with patch_jax_shaped_array():
        with open(params_path, "rb") as f:
            load_dict = pickle.load(f)

    # Try to load config
    config_path = checkpoint_dir / "config.pkl"
    if config_path.exists():
        with open(config_path, "rb") as f:
            config = pickle.load(f)
    else:
        # Use default config
        config = {
            "agent_name": "diffusion_gcbc",
            "goal_dim": 2,
            "horizon": 16,
            "n_action_steps": 8,
            "n_obs_steps": 1,
            "num_train_timesteps": 100,
            "num_inference_steps": 10,
            "lr": 1e-4,
            "weight_decay": 1e-6,
            "down_dims": (256, 512, 1024),
            "kernel_size": 5,
            "n_groups": 8,
            "cond_predict_scale": True,
            "diffusion_step_embed_dim": 256,
            "beta_schedule": "squaredcos_cap_v2",
        }
        print("Warning: No config file found, using defaults")

    return config, load_dict


def create_agent_from_checkpoint(config: dict, load_dict: dict, env) -> DiffusionGCBCAgent:
    """Create and restore agent from checkpoint.

    Args:
        config: Configuration dictionary
        load_dict: Loaded checkpoint dictionary
        env: Environment for shape inference

    Returns:
        Restored DiffusionGCBCAgent
    """
    # Get example shapes from environment
    obs_space = env.observation_space
    action_space = env.action_space

    if hasattr(obs_space, "shape"):
        obs_dim = obs_space.shape[0]
    else:
        obs_dim = 29  # Default for antmaze

    if hasattr(action_space, "shape"):
        action_dim = action_space.shape[0]
    else:
        action_dim = 8  # Default for antmaze

    # Create example batch
    ex_observations = np.zeros((1, obs_dim), dtype=np.float32)
    ex_actions = np.zeros((1, action_dim), dtype=np.float32)

    # Ensure config has required fields
    config = dict(config)
    config.setdefault("goal_dim", 2)
    config.setdefault("horizon", 16)
    config.setdefault("n_action_steps", 8)
    config.setdefault("n_obs_steps", 1)
    config.setdefault("num_train_timesteps", 100)
    config.setdefault("num_inference_steps", 10)

    # Create agent
    agent = DiffusionGCBCAgent.create(
        seed=0,
        ex_observations=ex_observations,
        ex_actions=ex_actions,
        config=config,
    )

    # Restore state from checkpoint
    agent = flax.serialization.from_state_dict(agent, load_dict["agent"])

    return agent


def make_env(env_name: str):
    """Create environment.

    Args:
        env_name: Environment name (dataset name like 'antmaze-large-navigate-v0')

    Returns:
        Gymnasium environment
    """
    import ogbench

    # Use ogbench.make_env_and_datasets with env_only=True
    # This is the recommended way to create environments (not gymnasium.make)
    env = ogbench.make_env_and_datasets(
        env_name,
        env_only=True,
        render_mode="rgb_array",
    )
    return env


def main():
    """Main entry point."""
    args = parse_args()

    print("=" * 60)
    print("Gemini-Guided Exploration")
    print("=" * 60)

    # Create environment
    print(f"\nCreating environment: {args.env_name}")
    env = make_env(args.env_name)

    # Get task info
    task_info = env.unwrapped.task_infos[args.task_id - 1]
    print(f"Task {args.task_id}:")
    print(f"  Init: {task_info['init_xy']}")
    print(f"  Goal: {task_info['goal_xy']}")

    # Load checkpoint
    print(f"\nLoading checkpoint...")
    config, load_dict = load_checkpoint(args.checkpoint_path, args.checkpoint_epoch)

    # Create agent
    print("Creating agent...")
    agent = create_agent_from_checkpoint(config, load_dict, env)
    print("Agent loaded successfully")

    # Create exploration config
    exploration_config = ExplorationConfig(
        outer_iterations=args.outer_iterations,
        rollout_horizon=args.rollout_horizon,
        replan_frequency=args.replan_frequency,
        success_threshold=args.success_threshold,
        save_images=args.save_images,
        output_dir=args.output_dir,
        verbose=args.verbose,
    )

    # Get API key
    api_key = args.api_key or os.environ.get("GOOGLE_API_KEY")
    if not api_key and not args.use_mock:
        print("\nWarning: No API key provided, using mock client")
        args.use_mock = True

    # Create exploration loop
    print("\nInitializing exploration loop...")
    exploration = create_exploration_loop(
        env=env,
        agent=agent,
        api_key=api_key,
        model_name=args.model_name,
        use_mock=args.use_mock,
        config=exploration_config,
        seed=args.seed,
    )

    # Test Gemini connection
    if not args.use_mock:
        print("Testing Gemini connection...")
        if exploration.gemini_client.test_connection():
            print("Connection successful!")
        else:
            print("Warning: Connection test failed, proceeding anyway...")

    # Run exploration
    print(f"\nStarting exploration for task {args.task_id}...")
    print("=" * 60)

    results = exploration.run(task_id=args.task_id)

    # Print results
    print("\n" + "=" * 60)
    print("Exploration Complete")
    print("=" * 60)
    print(f"Task ID: {results['task_id']}")
    print(f"Target goal: {results['target_goal']}")
    print(f"Best goal found: {results['best_goal']}")
    print(f"Best distance: {results['best_distance']:.4f}")
    print(f"Total iterations: {results['total_iterations']}")

    if results["best_distance"] < args.success_threshold:
        print("\nSUCCESS: Reached target goal!")
    else:
        print(f"\nDid not reach target (threshold: {args.success_threshold})")

    if args.save_images:
        print(f"\nOutput saved to: {args.output_dir}")

    # Cleanup
    env.close()

    return results


if __name__ == "__main__":
    main()
