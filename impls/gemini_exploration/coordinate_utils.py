"""Coordinate conversion utilities between world and Gemini pixel coordinates.

This module handles conversion between:
- World coordinates: (x, y) floats used by policy and environment
- Gemini pixel coordinates: [y, x] integers in [0-1000] range

Large maze bounds: X ∈ [-4, 40], Y ∈ [-4, 28]
"""

import numpy as np
from typing import Tuple, List, Optional


class CoordinateConverter:
    """Converts between world coordinates and Gemini pixel coordinates."""

    def __init__(
        self,
        world_x_min: float = -4.0,
        world_x_max: float = 40.0,
        world_y_min: float = -4.0,
        world_y_max: float = 28.0,
        pixel_size: int = 1000,
        maze_map: Optional[np.ndarray] = None,
        maze_unit: float = 4.0,
        offset_x: float = 4.0,
        offset_y: float = 4.0,
    ):
        """Initialize the coordinate converter.

        Args:
            world_x_min: Minimum x coordinate in world space
            world_x_max: Maximum x coordinate in world space
            world_y_min: Minimum y coordinate in world space
            world_y_max: Maximum y coordinate in world space
            pixel_size: Size of pixel space (0 to pixel_size-1)
            maze_map: 2D numpy array of maze (1=wall, 0=open)
            maze_unit: Size of each maze cell in world units
            offset_x: X offset for world coordinates
            offset_y: Y offset for world coordinates
        """
        self.world_x_min = world_x_min
        self.world_x_max = world_x_max
        self.world_y_min = world_y_min
        self.world_y_max = world_y_max
        self.pixel_size = pixel_size
        self.maze_map = maze_map
        self.maze_unit = maze_unit
        self.offset_x = offset_x
        self.offset_y = offset_y

        # Compute scale factors
        self.world_x_range = world_x_max - world_x_min
        self.world_y_range = world_y_max - world_y_min

    def world_to_pixel(self, world_xy: Tuple[float, float]) -> Tuple[int, int]:
        """Convert world coordinates to Gemini pixel coordinates.

        Args:
            world_xy: (x, y) tuple in world coordinates

        Returns:
            [y, x] tuple in pixel coordinates (Gemini format)
        """
        x, y = world_xy

        # Normalize to [0, 1]
        x_norm = (x - self.world_x_min) / self.world_x_range
        y_norm = (y - self.world_y_min) / self.world_y_range

        # Scale to pixel space
        # Note: In image coordinates, y increases downward, but in world coords y increases upward
        # So we flip y: pixel_y = (1 - y_norm) * (pixel_size - 1)
        pixel_x = int(x_norm * (self.pixel_size - 1))
        pixel_y = int((1 - y_norm) * (self.pixel_size - 1))

        # Clamp to valid range
        pixel_x = max(0, min(self.pixel_size - 1, pixel_x))
        pixel_y = max(0, min(self.pixel_size - 1, pixel_y))

        return (pixel_y, pixel_x)  # Return [y, x] for Gemini

    def pixel_to_world(self, pixel_yx: Tuple[int, int]) -> Tuple[float, float]:
        """Convert Gemini pixel coordinates to world coordinates.

        Args:
            pixel_yx: [y, x] tuple in pixel coordinates (Gemini format)

        Returns:
            (x, y) tuple in world coordinates
        """
        pixel_y, pixel_x = pixel_yx

        # Normalize from pixel space to [0, 1]
        x_norm = pixel_x / (self.pixel_size - 1)
        y_norm = 1 - (pixel_y / (self.pixel_size - 1))  # Flip y back

        # Scale to world coordinates
        x = x_norm * self.world_x_range + self.world_x_min
        y = y_norm * self.world_y_range + self.world_y_min

        return (x, y)

    def world_to_ij(self, world_xy: Tuple[float, float]) -> Tuple[int, int]:
        """Convert world coordinates to maze cell indices (i, j).

        Args:
            world_xy: (x, y) tuple in world coordinates

        Returns:
            (i, j) tuple of maze cell indices
        """
        x, y = world_xy
        i = int((y + self.offset_y + 0.5 * self.maze_unit) / self.maze_unit)
        j = int((x + self.offset_x + 0.5 * self.maze_unit) / self.maze_unit)
        return (i, j)

    def ij_to_world(self, ij: Tuple[int, int]) -> Tuple[float, float]:
        """Convert maze cell indices to world coordinates (center of cell).

        Args:
            ij: (i, j) tuple of maze cell indices

        Returns:
            (x, y) tuple in world coordinates
        """
        i, j = ij
        x = j * self.maze_unit - self.offset_x
        y = i * self.maze_unit - self.offset_y
        return (x, y)

    def is_valid_goal(self, world_xy: Tuple[float, float]) -> bool:
        """Check if a goal position is valid (not in a wall).

        Args:
            world_xy: (x, y) tuple in world coordinates

        Returns:
            True if the position is in an open corridor, False if in a wall
        """
        if self.maze_map is None:
            return True

        x, y = world_xy

        # Check bounds
        if x < self.world_x_min or x > self.world_x_max:
            return False
        if y < self.world_y_min or y > self.world_y_max:
            return False

        # Convert to maze cell
        i, j = self.world_to_ij(world_xy)

        # Check bounds of maze map
        if i < 0 or i >= self.maze_map.shape[0]:
            return False
        if j < 0 or j >= self.maze_map.shape[1]:
            return False

        # Check if cell is open (0 = open, 1 = wall)
        return self.maze_map[i, j] == 0

    def get_valid_random_goal(self, rng: np.random.Generator = None) -> Tuple[float, float]:
        """Sample a random valid goal position.

        Args:
            rng: Numpy random generator

        Returns:
            (x, y) tuple in world coordinates
        """
        if rng is None:
            rng = np.random.default_rng()

        if self.maze_map is None:
            # No maze map, sample uniformly
            x = rng.uniform(self.world_x_min, self.world_x_max)
            y = rng.uniform(self.world_y_min, self.world_y_max)
            return (x, y)

        # Find all open cells
        open_cells = []
        for i in range(self.maze_map.shape[0]):
            for j in range(self.maze_map.shape[1]):
                if self.maze_map[i, j] == 0:
                    open_cells.append((i, j))

        if not open_cells:
            raise ValueError("No open cells in maze")

        # Sample a random open cell
        cell = open_cells[rng.integers(len(open_cells))]

        # Convert to world coordinates with some noise within cell
        base_x, base_y = self.ij_to_world(cell)
        noise_x = rng.uniform(-self.maze_unit / 4, self.maze_unit / 4)
        noise_y = rng.uniform(-self.maze_unit / 4, self.maze_unit / 4)

        return (base_x + noise_x, base_y + noise_y)


def create_converter_for_env(env) -> CoordinateConverter:
    """Create a coordinate converter from an environment.

    Args:
        env: The maze environment

    Returns:
        CoordinateConverter configured for the environment
    """
    unwrapped = env.unwrapped

    maze_map = np.array(unwrapped.maze_map)
    maze_unit = unwrapped._maze_unit
    offset_x = unwrapped._offset_x
    offset_y = unwrapped._offset_y

    # Compute world bounds from maze dimensions
    num_rows, num_cols = maze_map.shape
    world_x_min = -offset_x
    world_x_max = (num_cols - 1) * maze_unit - offset_x
    world_y_min = -offset_y
    world_y_max = (num_rows - 1) * maze_unit - offset_y

    return CoordinateConverter(
        world_x_min=world_x_min,
        world_x_max=world_x_max,
        world_y_min=world_y_min,
        world_y_max=world_y_max,
        pixel_size=1000,
        maze_map=maze_map,
        maze_unit=maze_unit,
        offset_x=offset_x,
        offset_y=offset_y,
    )
