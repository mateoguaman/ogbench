"""Live visualization for exploration loop.

Provides real-time visualization of:
- Maze render with agent and goals
- Gemini's feedback and critique
- Goal proposals with reasoning

Supports both display and headless modes:
- Display mode: Interactive matplotlib/cv2 window
- Headless mode: Save frames to disk, optionally create video
"""

import numpy as np
from typing import Tuple, Optional, List
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import io
import time

from .coordinate_utils import CoordinateConverter


class LiveVisualizer:
    """Real-time visualization dashboard for exploration."""

    def __init__(
        self,
        converter: CoordinateConverter,
        output_dir: Optional[str] = None,
        display_mode: str = "auto",  # "auto", "display", "headless"
        window_size: Tuple[int, int] = (1200, 800),
        fps: int = 2,
    ):
        """Initialize the live visualizer.

        Args:
            converter: Coordinate converter for world <-> pixel
            output_dir: Directory to save frames (None = don't save)
            display_mode: "auto" detects display, "display" forces window, "headless" saves only
            fps: Target frames per second for display updates
        """
        self.converter = converter
        self.output_dir = Path(output_dir) if output_dir else None
        self.window_size = window_size
        self.fps = fps
        self.frame_count = 0
        self.start_time = time.time()

        # Detect display availability
        if display_mode == "auto":
            self.has_display = self._detect_display()
        elif display_mode == "display":
            self.has_display = True
        else:
            self.has_display = False

        # Initialize display backend
        self._display_backend = None
        self._fig = None
        self._ax = None
        self._img_display = None

        if self.has_display:
            self._init_display()

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.frames_dir = self.output_dir / "frames"
            self.frames_dir.mkdir(exist_ok=True)

        # Colors
        self.colors = {
            "background": (30, 30, 40),
            "panel": (45, 45, 55),
            "text": (220, 220, 220),
            "text_dim": (150, 150, 150),
            "success": (100, 200, 100),
            "failure": (200, 100, 100),
            "goal_current": (100, 255, 100),
            "goal_target": (255, 180, 50),
            "goal_failed": (255, 80, 80),
            "trajectory": (80, 150, 255),
            "agent": (255, 255, 100),
        }

    def _detect_display(self) -> bool:
        """Detect if a display is available."""
        import os

        # Check for common display indicators
        if os.environ.get("DISPLAY"):
            return True
        if os.environ.get("WAYLAND_DISPLAY"):
            return True
        # macOS always has a display if running interactively
        import sys
        if sys.platform == "darwin" and sys.stdout.isatty():
            return True
        return False

    def _init_display(self):
        """Initialize the display backend."""
        try:
            import matplotlib
            # Use TkAgg for interactive display, Agg for headless
            if self.has_display:
                matplotlib.use('TkAgg')
            else:
                matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            plt.ion()  # Interactive mode
            self._fig, self._ax = plt.subplots(1, 1, figsize=(12, 8))
            self._fig.canvas.manager.set_window_title('Gemini Exploration Dashboard')
            self._ax.axis('off')
            self._display_backend = "matplotlib"
            plt.show(block=False)
            plt.pause(0.1)
        except Exception as e:
            print(f"Warning: Could not initialize display: {e}")
            self.has_display = False

    def _wrap_text(self, text: str, max_width: int, font_size: int = 14) -> List[str]:
        """Wrap text to fit within a given width.

        Args:
            text: Text to wrap
            max_width: Maximum width in pixels
            font_size: Approximate font size for width calculation

        Returns:
            List of wrapped lines
        """
        # Approximate characters per line based on font size
        chars_per_line = max(10, max_width // (font_size * 0.6))

        words = text.split()
        lines = []
        current_line = []
        current_length = 0

        for word in words:
            word_length = len(word) + 1  # +1 for space
            if current_length + word_length <= chars_per_line:
                current_line.append(word)
                current_length += word_length
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
                current_length = len(word)

        if current_line:
            lines.append(' '.join(current_line))

        return lines if lines else ['']

    def _draw_text(
        self,
        draw: ImageDraw.ImageDraw,
        pos: Tuple[int, int],
        text: str,
        color: Tuple[int, int, int],
        font_size: int = 14,
        max_width: Optional[int] = None,
    ) -> int:
        """Draw text with optional wrapping, return height used.

        Args:
            draw: PIL ImageDraw object
            pos: (x, y) position
            text: Text to draw
            color: RGB color
            font_size: Font size (approximate)
            max_width: Max width for wrapping (None = no wrap)

        Returns:
            Total height used by the text
        """
        x, y = pos
        line_height = font_size + 4

        if max_width:
            lines = self._wrap_text(text, max_width, font_size)
        else:
            lines = [text]

        for line in lines:
            draw.text((x, y), line, fill=color)
            y += line_height

        return len(lines) * line_height

    def _world_to_panel_coords(
        self, world_xy: Tuple[float, float], panel_size: int, margin: int = 10
    ) -> Tuple[int, int]:
        """Convert world coordinates to panel pixel coordinates."""
        x, y = world_xy

        # Normalize to [0, 1]
        x_norm = (x - self.converter.world_x_min) / self.converter.world_x_range
        y_norm = (y - self.converter.world_y_min) / self.converter.world_y_range

        # Convert to panel coordinates (y is flipped)
        usable_size = panel_size - 2 * margin
        px = int(margin + x_norm * usable_size)
        py = int(margin + (1 - y_norm) * usable_size)

        return (px, py)

    def _draw_maze_panel(
        self,
        base_render: np.ndarray,
        panel_size: int,
        current_goal: Optional[Tuple[float, float]] = None,
        target_goal: Optional[Tuple[float, float]] = None,
        agent_position: Optional[Tuple[float, float]] = None,
        trajectory: Optional[np.ndarray] = None,
        past_goals: Optional[List[Tuple[Tuple[float, float], bool]]] = None,
    ) -> Image.Image:
        """Create the maze visualization panel.

        Args:
            base_render: Raw environment render
            panel_size: Size of the panel (square)
            current_goal: Current goal being attempted
            target_goal: Ultimate target goal
            agent_position: Current agent position
            trajectory: Array of trajectory positions
            past_goals: List of (goal, success) tuples

        Returns:
            PIL Image of the maze panel
        """
        # Resize base render to panel size
        if base_render.shape[-1] == 4:
            base_render = base_render[:, :, :3]

        pil_render = Image.fromarray(base_render.astype(np.uint8))
        panel = pil_render.resize((panel_size, panel_size), Image.LANCZOS)
        draw = ImageDraw.Draw(panel)

        margin = 10

        # Draw trajectory
        if trajectory is not None and len(trajectory) > 1:
            points = [
                self._world_to_panel_coords((p[0], p[1]), panel_size, margin)
                for p in trajectory
            ]
            for i in range(len(points) - 1):
                draw.line([points[i], points[i + 1]],
                         fill=self.colors["trajectory"], width=2)

        # Draw past goals
        if past_goals:
            for goal_xy, success in past_goals:
                px, py = self._world_to_panel_coords(goal_xy, panel_size, margin)
                color = self.colors["success"] if success else self.colors["goal_failed"]
                r = 5
                draw.ellipse([px - r, py - r, px + r, py + r], fill=color)

        # Draw target goal (orange)
        if target_goal:
            px, py = self._world_to_panel_coords(target_goal, panel_size, margin)
            r = 10
            draw.ellipse([px - r, py - r, px + r, py + r],
                        fill=self.colors["goal_target"],
                        outline=(0, 0, 0), width=2)
            # Label
            draw.text((px + 12, py - 6), "TARGET", fill=self.colors["goal_target"])

        # Draw current goal (green)
        if current_goal:
            px, py = self._world_to_panel_coords(current_goal, panel_size, margin)
            r = 8
            draw.ellipse([px - r, py - r, px + r, py + r],
                        fill=self.colors["goal_current"],
                        outline=(0, 0, 0), width=2)

        # Draw agent position (yellow)
        if agent_position:
            px, py = self._world_to_panel_coords(agent_position, panel_size, margin)
            r = 6
            draw.ellipse([px - r, py - r, px + r, py + r],
                        fill=self.colors["agent"],
                        outline=(0, 0, 0), width=2)

        return panel

    def create_dashboard(
        self,
        base_render: np.ndarray,
        iteration: int,
        total_iterations: int,
        current_goal: Optional[Tuple[float, float]] = None,
        target_goal: Optional[Tuple[float, float]] = None,
        agent_position: Optional[Tuple[float, float]] = None,
        trajectory: Optional[np.ndarray] = None,
        past_goals: Optional[List[Tuple[Tuple[float, float], bool]]] = None,
        distance_to_goal: Optional[float] = None,
        steps_taken: Optional[int] = None,
        gemini_feedback: Optional[str] = None,
        gemini_preference: Optional[int] = None,
        proposed_goal: Optional[Tuple[float, float]] = None,
        proposal_reasoning: Optional[str] = None,
        status: str = "Running",
    ) -> Image.Image:
        """Create a full dashboard image.

        Args:
            base_render: Raw environment render
            iteration: Current iteration number
            total_iterations: Total number of iterations
            current_goal: Current goal being attempted
            target_goal: Ultimate target goal
            agent_position: Current agent position
            trajectory: Array of trajectory positions
            past_goals: List of (goal, success) tuples
            distance_to_goal: Distance from agent to goal
            steps_taken: Steps taken in current rollout
            gemini_feedback: Feedback text from Gemini
            gemini_preference: Preference (0 or 1) from Gemini
            proposed_goal: New goal proposed by Gemini
            proposal_reasoning: Reasoning for the proposed goal
            status: Current status string

        Returns:
            PIL Image of the complete dashboard
        """
        width, height = self.window_size

        # Create base image
        dashboard = Image.new('RGB', (width, height), self.colors["background"])
        draw = ImageDraw.Draw(dashboard)

        # Layout
        maze_panel_size = min(height - 40, width // 2 - 40)
        maze_x = 20
        maze_y = 60

        info_x = maze_panel_size + 60
        info_width = width - info_x - 20

        # Title bar
        title = f"Gemini Exploration Dashboard - Iteration {iteration + 1}/{total_iterations}"
        draw.text((20, 15), title, fill=self.colors["text"])
        draw.text((width - 200, 15), f"Status: {status}",
                 fill=self.colors["success"] if status == "Success" else self.colors["text"])

        # Maze panel
        maze_panel = self._draw_maze_panel(
            base_render=base_render,
            panel_size=maze_panel_size,
            current_goal=current_goal,
            target_goal=target_goal,
            agent_position=agent_position,
            trajectory=trajectory,
            past_goals=past_goals,
        )
        dashboard.paste(maze_panel, (maze_x, maze_y))

        # Draw border around maze
        draw.rectangle(
            [maze_x - 2, maze_y - 2, maze_x + maze_panel_size + 2, maze_y + maze_panel_size + 2],
            outline=self.colors["text_dim"], width=1
        )

        # Info panels on the right
        panel_y = maze_y
        panel_height = (maze_panel_size - 20) // 3

        # Panel 1: Current State
        draw.rectangle(
            [info_x, panel_y, info_x + info_width, panel_y + panel_height],
            fill=self.colors["panel"]
        )
        y = panel_y + 10
        draw.text((info_x + 10, y), "CURRENT STATE", fill=self.colors["text"])
        y += 25

        if current_goal:
            draw.text((info_x + 10, y), f"Current Goal: ({current_goal[0]:.1f}, {current_goal[1]:.1f})",
                     fill=self.colors["goal_current"])
            y += 20
        if target_goal:
            draw.text((info_x + 10, y), f"Target Goal: ({target_goal[0]:.1f}, {target_goal[1]:.1f})",
                     fill=self.colors["goal_target"])
            y += 20
        if agent_position:
            draw.text((info_x + 10, y), f"Agent Position: ({agent_position[0]:.1f}, {agent_position[1]:.1f})",
                     fill=self.colors["agent"])
            y += 20
        if distance_to_goal is not None:
            dist_color = self.colors["success"] if distance_to_goal < 0.5 else self.colors["text"]
            draw.text((info_x + 10, y), f"Distance to Goal: {distance_to_goal:.2f}", fill=dist_color)
            y += 20
        if steps_taken is not None:
            draw.text((info_x + 10, y), f"Steps Taken: {steps_taken}", fill=self.colors["text_dim"])

        # Panel 2: Gemini Feedback
        panel_y += panel_height + 10
        draw.rectangle(
            [info_x, panel_y, info_x + info_width, panel_y + panel_height],
            fill=self.colors["panel"]
        )
        y = panel_y + 10
        pref_text = ""
        pref_color = self.colors["text"]
        if gemini_preference is not None:
            pref_text = " - SUCCESS" if gemini_preference == 1 else " - FAILED"
            pref_color = self.colors["success"] if gemini_preference == 1 else self.colors["failure"]
        draw.text((info_x + 10, y), f"GEMINI FEEDBACK{pref_text}", fill=pref_color)
        y += 25

        if gemini_feedback:
            y += self._draw_text(draw, (info_x + 10, y), gemini_feedback,
                                self.colors["text_dim"], max_width=info_width - 20)
        else:
            draw.text((info_x + 10, y), "Awaiting evaluation...", fill=self.colors["text_dim"])

        # Panel 3: Goal Proposal
        panel_y += panel_height + 10
        draw.rectangle(
            [info_x, panel_y, info_x + info_width, panel_y + panel_height],
            fill=self.colors["panel"]
        )
        y = panel_y + 10
        draw.text((info_x + 10, y), "GEMINI GOAL PROPOSAL", fill=self.colors["text"])
        y += 25

        if proposed_goal:
            draw.text((info_x + 10, y), f"Proposed Goal: ({proposed_goal[0]:.1f}, {proposed_goal[1]:.1f})",
                     fill=self.colors["goal_current"])
            y += 20
            if proposal_reasoning:
                y += self._draw_text(draw, (info_x + 10, y), f"Reasoning: {proposal_reasoning}",
                                    self.colors["text_dim"], max_width=info_width - 20)
        else:
            draw.text((info_x + 10, y), "Awaiting proposal...", fill=self.colors["text_dim"])

        # Legend at bottom
        legend_y = height - 30
        legend_items = [
            ("Agent", self.colors["agent"]),
            ("Current Goal", self.colors["goal_current"]),
            ("Target", self.colors["goal_target"]),
            ("Failed", self.colors["goal_failed"]),
            ("Trajectory", self.colors["trajectory"]),
        ]
        x = 20
        for label, color in legend_items:
            draw.ellipse([x, legend_y + 2, x + 12, legend_y + 14], fill=color)
            draw.text((x + 18, legend_y), label, fill=self.colors["text_dim"])
            x += len(label) * 8 + 40

        return dashboard

    def update(
        self,
        base_render: np.ndarray,
        iteration: int,
        total_iterations: int,
        **kwargs
    ):
        """Update the visualization.

        Args:
            base_render: Raw environment render
            iteration: Current iteration number
            total_iterations: Total number of iterations
            **kwargs: Additional arguments passed to create_dashboard
        """
        # Create dashboard
        dashboard = self.create_dashboard(
            base_render=base_render,
            iteration=iteration,
            total_iterations=total_iterations,
            **kwargs
        )

        # Save frame if output_dir is set
        if self.output_dir:
            frame_path = self.frames_dir / f"frame_{self.frame_count:05d}.png"
            dashboard.save(frame_path)

        self.frame_count += 1

        # Update display if available
        if self.has_display and self._display_backend == "matplotlib":
            import matplotlib.pyplot as plt

            self._ax.clear()
            self._ax.imshow(np.array(dashboard))
            self._ax.axis('off')
            self._fig.canvas.draw()
            self._fig.canvas.flush_events()
            plt.pause(0.01)

        return dashboard

    def show_message(self, message: str, duration: float = 2.0):
        """Show a message on the display.

        Args:
            message: Message to display
            duration: How long to show (seconds)
        """
        if self.has_display and self._display_backend == "matplotlib":
            import matplotlib.pyplot as plt

            self._ax.clear()
            self._ax.text(0.5, 0.5, message, fontsize=20, ha='center', va='center',
                         transform=self._ax.transAxes, color='white',
                         bbox=dict(boxstyle='round', facecolor='#2d2d3d'))
            self._ax.set_facecolor('#1e1e28')
            self._ax.axis('off')
            self._fig.canvas.draw()
            self._fig.canvas.flush_events()
            plt.pause(duration)

    def create_video(self, output_path: str = "exploration.mp4", fps: int = 2):
        """Create a video from saved frames.

        Args:
            output_path: Path for output video
            fps: Frames per second
        """
        if not self.output_dir:
            print("No output directory set, cannot create video")
            return

        try:
            import cv2

            frames = sorted(self.frames_dir.glob("frame_*.png"))
            if not frames:
                print("No frames found")
                return

            # Read first frame to get dimensions
            first_frame = cv2.imread(str(frames[0]))
            height, width = first_frame.shape[:2]

            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_path = self.output_dir / output_path
            out = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

            for frame_path in frames:
                frame = cv2.imread(str(frame_path))
                out.write(frame)

            out.release()
            print(f"Video saved to: {video_path}")

        except ImportError:
            print("OpenCV not installed, cannot create video. Install with: pip install opencv-python")
        except Exception as e:
            print(f"Error creating video: {e}")

    def close(self):
        """Close the visualizer and clean up."""
        if self.has_display and self._display_backend == "matplotlib":
            import matplotlib.pyplot as plt
            plt.close(self._fig)


def create_live_visualizer(
    converter: CoordinateConverter,
    output_dir: Optional[str] = None,
    display_mode: str = "auto",
    window_size: Tuple[int, int] = (1200, 800),
) -> LiveVisualizer:
    """Factory function to create a live visualizer.

    Args:
        converter: Coordinate converter for the environment
        output_dir: Directory to save frames (None = don't save)
        display_mode: "auto", "display", or "headless"
        window_size: Size of the visualization window

    Returns:
        LiveVisualizer instance
    """
    return LiveVisualizer(
        converter=converter,
        output_dir=output_dir,
        display_mode=display_mode,
        window_size=window_size,
    )
