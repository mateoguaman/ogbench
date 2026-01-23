"""Memory data structures for storing exploration history.

This module implements the memory R from Algorithm 1, storing attempt history
with goals, preferences, and feedback from Gemini.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np


@dataclass
class MemoryEntry:
    """A single memory entry representing one exploration attempt."""

    goal_xy: Tuple[float, float]
    preference: int  # 0 = failure, 1 = success
    feedback: str
    distance_achieved: float
    steps_taken: int
    trajectory_positions: Optional[np.ndarray] = None  # Shape: (steps, 2)
    iteration: int = 0

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "goal_xy": list(self.goal_xy),
            "preference": self.preference,
            "feedback": self.feedback,
            "distance_achieved": self.distance_achieved,
            "steps_taken": self.steps_taken,
            "iteration": self.iteration,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryEntry":
        """Create from dictionary."""
        return cls(
            goal_xy=tuple(data["goal_xy"]),
            preference=data["preference"],
            feedback=data["feedback"],
            distance_achieved=data["distance_achieved"],
            steps_taken=data["steps_taken"],
            iteration=data.get("iteration", 0),
        )


@dataclass
class ExplorationMemory:
    """Memory structure for storing exploration attempts (R in Algorithm 1)."""

    entries: List[MemoryEntry] = field(default_factory=list)
    max_entries: int = 100  # Maximum entries to keep

    def add(self, entry: MemoryEntry):
        """Add a new entry to memory."""
        self.entries.append(entry)
        # Trim if too many entries
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries :]

    def clear(self):
        """Clear all entries from memory."""
        self.entries = []

    def get_failures(self) -> List[MemoryEntry]:
        """Get all failed attempts (preference=0)."""
        return [e for e in self.entries if e.preference == 0]

    def get_successes(self) -> List[MemoryEntry]:
        """Get all successful attempts (preference=1)."""
        return [e for e in self.entries if e.preference == 1]

    def get_recent(self, n: int = 5) -> List[MemoryEntry]:
        """Get the n most recent entries."""
        return self.entries[-n:] if len(self.entries) >= n else self.entries

    def get_failed_goals(self) -> List[Tuple[float, float]]:
        """Get all goal positions from failed attempts."""
        return [e.goal_xy for e in self.entries if e.preference == 0]

    def get_all_goals(self) -> List[Tuple[float, float]]:
        """Get all attempted goal positions."""
        return [e.goal_xy for e in self.entries]

    def format_for_prompt(self, max_entries: int = 10) -> str:
        """Format memory entries for inclusion in a prompt.

        Args:
            max_entries: Maximum number of entries to include

        Returns:
            Formatted string summarizing recent attempts
        """
        if not self.entries:
            return "No previous attempts."

        recent = self.get_recent(max_entries)
        lines = []

        for i, entry in enumerate(recent, 1):
            status = "SUCCESS" if entry.preference == 1 else "FAILED"
            x, y = entry.goal_xy
            lines.append(
                f"Attempt {i}: Goal ({x:.1f}, {y:.1f}) - {status} "
                f"(dist={entry.distance_achieved:.2f}, steps={entry.steps_taken})"
            )
            if entry.feedback:
                # Truncate long feedback
                feedback = entry.feedback[:100] + "..." if len(entry.feedback) > 100 else entry.feedback
                lines.append(f"   Feedback: {feedback}")

        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.entries)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "entries": [e.to_dict() for e in self.entries],
            "max_entries": self.max_entries,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExplorationMemory":
        """Create from dictionary."""
        memory = cls(max_entries=data.get("max_entries", 100))
        memory.entries = [MemoryEntry.from_dict(e) for e in data.get("entries", [])]
        return memory


@dataclass
class ExplorationState:
    """State of the exploration loop for checkpointing."""

    target_goal_xy: Tuple[float, float]
    best_goal_xy: Tuple[float, float]
    current_goal_xy: Tuple[float, float]
    iteration: int
    memory: ExplorationMemory
    task_id: int

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "target_goal_xy": list(self.target_goal_xy),
            "best_goal_xy": list(self.best_goal_xy),
            "current_goal_xy": list(self.current_goal_xy),
            "iteration": self.iteration,
            "memory": self.memory.to_dict(),
            "task_id": self.task_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExplorationState":
        """Create from dictionary."""
        return cls(
            target_goal_xy=tuple(data["target_goal_xy"]),
            best_goal_xy=tuple(data["best_goal_xy"]),
            current_goal_xy=tuple(data["current_goal_xy"]),
            iteration=data["iteration"],
            memory=ExplorationMemory.from_dict(data["memory"]),
            task_id=data["task_id"],
        )
