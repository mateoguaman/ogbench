"""Maze visualization utilities for Gemini interaction.

This module creates annotated images for Gemini:
- Upscale 64x64 → 512x512 for better vision
- Draw goal markers (green), past goals (red), trajectory (blue)
- Top-down view from environment render
"""

import numpy as np
from typing import List, Tuple, Optional
from PIL import Image, ImageDraw
import io
import base64

from .coordinate_utils import CoordinateConverter


class MazeVisualizer:
    """Creates annotated maze images for Gemini."""

    def __init__(
        self,
        converter: CoordinateConverter,
        output_size: int = 512,
        input_size: int = 64,
    ):
        """Initialize the maze visualizer.

        Args:
            converter: Coordinate converter for world <-> pixel
            output_size: Size of output images (square)
            input_size: Expected size of input renders
        """
        self.converter = converter
        self.output_size = output_size
        self.input_size = input_size

        # Color definitions (RGB)
        self.colors = {
            "current_goal": (0, 255, 0),  # Green
            "best_goal": (0, 200, 0),  # Dark green
            "past_goal_failure": (255, 0, 0),  # Red
            "past_goal_success": (0, 200, 0),  # Dark green
            "trajectory": (0, 100, 255),  # Blue
            "agent": (255, 255, 0),  # Yellow
            "target": (255, 165, 0),  # Orange
        }

    def _upscale_image(self, image: np.ndarray) -> Image.Image:
        """Upscale a rendered image.

        Args:
            image: Input image as numpy array (H, W, 3) or (H, W, 4)

        Returns:
            Upscaled PIL Image
        """
        if image.shape[-1] == 4:
            # Remove alpha channel
            image = image[:, :, :3]

        pil_image = Image.fromarray(image.astype(np.uint8))
        return pil_image.resize((self.output_size, self.output_size), Image.NEAREST)

    def _world_to_image_coords(
        self, world_xy: Tuple[float, float], image_size: int
    ) -> Tuple[int, int]:
        """Convert world coordinates to image pixel coordinates.

        Args:
            world_xy: (x, y) in world coordinates
            image_size: Size of the image

        Returns:
            (img_x, img_y) pixel coordinates in the image
        """
        x, y = world_xy

        # Normalize to [0, 1]
        x_norm = (x - self.converter.world_x_min) / self.converter.world_x_range
        y_norm = (y - self.converter.world_y_min) / self.converter.world_y_range

        # Convert to image coordinates (y is flipped)
        img_x = int(x_norm * (image_size - 1))
        img_y = int((1 - y_norm) * (image_size - 1))

        return (img_x, img_y)

    def _draw_circle(
        self,
        draw: ImageDraw.ImageDraw,
        center: Tuple[int, int],
        radius: int,
        color: Tuple[int, int, int],
        outline: Optional[Tuple[int, int, int]] = None,
        outline_width: int = 2,
    ):
        """Draw a filled circle with optional outline.

        Args:
            draw: PIL ImageDraw object
            center: (x, y) center of circle
            radius: Radius in pixels
            color: Fill color (RGB)
            outline: Outline color (RGB), optional
            outline_width: Width of outline
        """
        x, y = center
        bbox = [x - radius, y - radius, x + radius, y + radius]
        draw.ellipse(bbox, fill=color, outline=outline, width=outline_width)

    def _draw_marker(
        self,
        draw: ImageDraw.ImageDraw,
        world_xy: Tuple[float, float],
        color: Tuple[int, int, int],
        image_size: int,
        radius: int = 8,
        outline: Optional[Tuple[int, int, int]] = (255, 255, 255),
    ):
        """Draw a marker at a world coordinate.

        Args:
            draw: PIL ImageDraw object
            world_xy: (x, y) in world coordinates
            color: Marker color (RGB)
            image_size: Size of the image
            radius: Marker radius in pixels
            outline: Outline color (RGB)
        """
        img_coords = self._world_to_image_coords(world_xy, image_size)
        self._draw_circle(draw, img_coords, radius, color, outline)

    def _draw_trajectory(
        self,
        draw: ImageDraw.ImageDraw,
        positions: np.ndarray,
        color: Tuple[int, int, int],
        image_size: int,
        line_width: int = 3,
    ):
        """Draw a trajectory as connected line segments.

        Args:
            draw: PIL ImageDraw object
            positions: (N, 2) array of (x, y) world coordinates
            color: Line color (RGB)
            image_size: Size of the image
            line_width: Width of the line
        """
        if len(positions) < 2:
            return

        # Convert all positions to image coordinates
        img_points = [
            self._world_to_image_coords((pos[0], pos[1]), image_size)
            for pos in positions
        ]

        # Draw lines between consecutive points
        for i in range(len(img_points) - 1):
            draw.line([img_points[i], img_points[i + 1]], fill=color, width=line_width)

    def create_maze_image(
        self,
        base_render: np.ndarray,
        current_goal: Optional[Tuple[float, float]] = None,
        target_goal: Optional[Tuple[float, float]] = None,
        past_goals: Optional[List[Tuple[Tuple[float, float], bool]]] = None,
        trajectory: Optional[np.ndarray] = None,
        agent_position: Optional[Tuple[float, float]] = None,
    ) -> Image.Image:
        """Create an annotated maze image.

        Args:
            base_render: Raw render from environment (64x64 or similar)
            current_goal: Current goal (x, y) - shown in green
            target_goal: Ultimate target (x, y) - shown in orange
            past_goals: List of (goal_xy, success) tuples - failures in red, successes in dark green
            trajectory: (N, 2) array of trajectory positions - shown in blue
            agent_position: Current agent position (x, y) - shown in yellow

        Returns:
            Annotated PIL Image
        """
        # Upscale base image
        image = self._upscale_image(base_render)
        draw = ImageDraw.Draw(image)
        size = self.output_size

        # Draw trajectory first (so it's behind markers)
        if trajectory is not None and len(trajectory) > 0:
            self._draw_trajectory(draw, trajectory, self.colors["trajectory"], size)

        # Draw past goals
        if past_goals:
            for goal_xy, success in past_goals:
                color = self.colors["past_goal_success"] if success else self.colors["past_goal_failure"]
                self._draw_marker(draw, goal_xy, color, size, radius=6)

        # Draw target goal (ultimate target)
        if target_goal is not None:
            self._draw_marker(
                draw, target_goal, self.colors["target"], size, radius=10,
                outline=(0, 0, 0)
            )

        # Draw current goal
        if current_goal is not None:
            self._draw_marker(
                draw, current_goal, self.colors["current_goal"], size, radius=10,
                outline=(0, 0, 0)
            )

        # Draw agent position
        if agent_position is not None:
            self._draw_marker(
                draw, agent_position, self.colors["agent"], size, radius=6,
                outline=(0, 0, 0)
            )

        return image

    def create_proposal_image(
        self,
        base_render: np.ndarray,
        target_goal: Tuple[float, float],
        best_goal: Optional[Tuple[float, float]] = None,
        past_goals: Optional[List[Tuple[Tuple[float, float], bool]]] = None,
        agent_position: Optional[Tuple[float, float]] = None,
    ) -> Image.Image:
        """Create an image for goal proposal (asking Gemini to suggest a goal).

        Args:
            base_render: Raw render from environment
            target_goal: Ultimate target goal (shown in orange)
            best_goal: Best goal so far (shown in green)
            past_goals: List of (goal_xy, success) tuples
            agent_position: Starting position of agent

        Returns:
            Annotated PIL Image
        """
        return self.create_maze_image(
            base_render=base_render,
            current_goal=best_goal,  # Best goal shown as "current"
            target_goal=target_goal,
            past_goals=past_goals,
            trajectory=None,
            agent_position=agent_position,
        )

    def create_evaluation_image(
        self,
        base_render: np.ndarray,
        goal: Tuple[float, float],
        trajectory: np.ndarray,
        final_position: Tuple[float, float],
    ) -> Image.Image:
        """Create an image for trajectory evaluation.

        Args:
            base_render: Raw render from environment
            goal: Target goal for this attempt
            trajectory: (N, 2) array of trajectory positions
            final_position: Final agent position

        Returns:
            Annotated PIL Image
        """
        return self.create_maze_image(
            base_render=base_render,
            current_goal=goal,
            target_goal=None,
            past_goals=None,
            trajectory=trajectory,
            agent_position=final_position,
        )

    def image_to_base64(self, image: Image.Image, format: str = "PNG") -> str:
        """Convert PIL Image to base64 string.

        Args:
            image: PIL Image
            format: Image format (PNG, JPEG, etc.)

        Returns:
            Base64 encoded string
        """
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def image_to_bytes(self, image: Image.Image, format: str = "PNG") -> bytes:
        """Convert PIL Image to bytes.

        Args:
            image: PIL Image
            format: Image format (PNG, JPEG, etc.)

        Returns:
            Image as bytes
        """
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        return buffer.getvalue()

    def save_image(
        self, image: Image.Image, path: str, format: Optional[str] = None
    ):
        """Save PIL Image to file.

        Args:
            image: PIL Image
            path: Output file path
            format: Image format (inferred from path if not specified)
        """
        image.save(path, format=format)


def create_legend_text() -> str:
    """Create a text legend explaining the visualization.

    Returns:
        String describing the visualization colors
    """
    return """
Legend:
- Green circle: Current/best goal position
- Orange circle: Ultimate target goal
- Red circles: Failed goal attempts
- Blue line: Robot trajectory
- Yellow circle: Robot current position
"""
