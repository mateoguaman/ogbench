"""Gemini-guided exploration for goal-conditioned policy learning.

This package implements Algorithm 1 from "State-based Exploration with Rich Feedback",
integrating Gemini Robotics-ER with a trained diffusion GCBC policy.

Main components:
- coordinate_utils: World <-> pixel coordinate conversion
- memory: Goal/feedback memory structures
- maze_visualizer: Annotated rendering for Gemini
- gemini_client: Gemini API wrapper
- prompts: Prompt templates
- exploration_loop: Main Algorithm 1 implementation

Usage:
    from gemini_exploration import (
        ExplorationLoop,
        ExplorationConfig,
        create_exploration_loop,
        create_client,
        CoordinateConverter,
    )
"""

from .coordinate_utils import CoordinateConverter, create_converter_for_env
from .memory import ExplorationMemory, MemoryEntry, ExplorationState
from .maze_visualizer import MazeVisualizer
from .gemini_client import GeminiClient, MockGeminiClient, create_client
from .exploration_loop import ExplorationLoop, ExplorationConfig, create_exploration_loop

__all__ = [
    # Coordinate utilities
    "CoordinateConverter",
    "create_converter_for_env",
    # Memory
    "ExplorationMemory",
    "MemoryEntry",
    "ExplorationState",
    # Visualization
    "MazeVisualizer",
    # Gemini client
    "GeminiClient",
    "MockGeminiClient",
    "create_client",
    # Exploration loop
    "ExplorationLoop",
    "ExplorationConfig",
    "create_exploration_loop",
]
