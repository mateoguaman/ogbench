"""Gemini API client for goal proposal and trajectory evaluation.

This module wraps the Gemini Robotics-ER API for:
- propose_goal(): Given maze image + memory, return new goal coordinates
- evaluate_attempt(): Given trajectory image, return (preference, feedback)
"""

import json
import re
from typing import Tuple, Optional, Dict, Any
from PIL import Image
import io

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

from .prompts import (
    GOAL_PROPOSAL_SYSTEM,
    TRAJECTORY_EVALUATION_SYSTEM,
    format_goal_proposal_prompt,
    format_evaluation_prompt,
)
from .coordinate_utils import CoordinateConverter


class GeminiClient:
    """Client for interacting with Gemini Robotics-ER API."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.0-flash",
        converter: Optional[CoordinateConverter] = None,
    ):
        """Initialize the Gemini client.

        Args:
            api_key: Google API key
            model_name: Gemini model to use
            converter: Coordinate converter for pixel <-> world
        """
        if not GENAI_AVAILABLE:
            raise ImportError(
                "google-genai package not installed. "
                "Install with: pip install google-genai"
            )

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.converter = converter

        # Generation config for JSON responses
        self.generation_config = types.GenerateContentConfig(
            temperature=0.2,
            max_output_tokens=1024,
        )

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        """Parse JSON from response text, handling markdown fences.

        Args:
            text: Response text that may contain JSON

        Returns:
            Parsed JSON as dictionary

        Raises:
            ValueError: If JSON parsing fails
        """
        # Remove markdown code fences if present
        text = text.strip()

        # Try to extract JSON from markdown code block
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
        if json_match:
            text = json_match.group(1).strip()

        # Try to find JSON object directly
        json_obj_match = re.search(r'\{[\s\S]*\}', text)
        if json_obj_match:
            text = json_obj_match.group(0)

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON response: {e}\nText: {text}")

    def _image_to_part(self, image: Image.Image) -> types.Part:
        """Convert PIL Image to Gemini Part.

        Args:
            image: PIL Image

        Returns:
            Gemini Part with inline image data
        """
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()

        return types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/png",
        )

    def propose_goal(
        self,
        maze_image: Image.Image,
        memory_summary: str = "",
    ) -> Tuple[Tuple[float, float], str]:
        """Propose a new goal position based on maze image and memory.

        Args:
            maze_image: Annotated maze image showing current state
            memory_summary: Formatted summary of previous attempts

        Returns:
            Tuple of ((x, y) world coordinates, reasoning string)

        Raises:
            ValueError: If response parsing fails or goal is invalid
        """
        # Format the prompt
        user_prompt = format_goal_proposal_prompt(memory_summary)

        # Create the message with image
        image_part = self._image_to_part(maze_image)

        # Make API call
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(GOAL_PROPOSAL_SYSTEM),
                    ],
                ),
                types.Content(
                    role="user",
                    parts=[
                        image_part,
                        types.Part.from_text(user_prompt),
                    ],
                ),
            ],
            config=self.generation_config,
        )

        # Parse response
        response_text = response.text
        parsed = self._parse_json_response(response_text)

        # Extract point [y, x] in pixel coordinates
        point = parsed.get("point")
        if point is None or len(point) != 2:
            raise ValueError(f"Invalid point in response: {parsed}")

        pixel_y, pixel_x = int(point[0]), int(point[1])
        reasoning = parsed.get("reasoning", "")

        # Convert to world coordinates
        if self.converter:
            world_xy = self.converter.pixel_to_world((pixel_y, pixel_x))
        else:
            # Return pixel coordinates if no converter
            world_xy = (float(pixel_x), float(pixel_y))

        return world_xy, reasoning

    def evaluate_attempt(
        self,
        trajectory_image: Image.Image,
        distance_to_goal: float,
        steps_taken: int,
    ) -> Tuple[int, str]:
        """Evaluate a navigation attempt.

        Args:
            trajectory_image: Image showing trajectory and goal
            distance_to_goal: Final distance to goal
            steps_taken: Number of steps in trajectory

        Returns:
            Tuple of (preference (0 or 1), feedback string)

        Raises:
            ValueError: If response parsing fails
        """
        # Format the prompt
        user_prompt = format_evaluation_prompt(distance_to_goal, steps_taken)

        # Create the message with image
        image_part = self._image_to_part(trajectory_image)

        # Make API call
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(TRAJECTORY_EVALUATION_SYSTEM),
                    ],
                ),
                types.Content(
                    role="user",
                    parts=[
                        image_part,
                        types.Part.from_text(user_prompt),
                    ],
                ),
            ],
            config=self.generation_config,
        )

        # Parse response
        response_text = response.text
        parsed = self._parse_json_response(response_text)

        # Extract preference and feedback
        preference = parsed.get("preference")
        if preference not in [0, 1]:
            # Try to infer from distance
            preference = 1 if distance_to_goal < 0.5 else 0

        feedback = parsed.get("feedback", "No feedback provided")

        return int(preference), feedback

    def test_connection(self) -> bool:
        """Test the API connection.

        Returns:
            True if connection successful
        """
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents="Say 'hello' in JSON format: {\"message\": \"hello\"}",
                config=types.GenerateContentConfig(max_output_tokens=50),
            )
            _ = self._parse_json_response(response.text)
            return True
        except Exception as e:
            print(f"Connection test failed: {e}")
            return False


class MockGeminiClient:
    """Mock client for testing without API calls."""

    def __init__(
        self,
        converter: Optional[CoordinateConverter] = None,
    ):
        """Initialize mock client.

        Args:
            converter: Coordinate converter for generating valid goals
        """
        self.converter = converter
        self.call_count = 0

    def propose_goal(
        self,
        maze_image: Image.Image,
        memory_summary: str = "",
    ) -> Tuple[Tuple[float, float], str]:
        """Return a random valid goal.

        Args:
            maze_image: Ignored
            memory_summary: Ignored

        Returns:
            Random goal and reasoning
        """
        self.call_count += 1

        if self.converter:
            import numpy as np
            rng = np.random.default_rng(self.call_count)
            goal = self.converter.get_valid_random_goal(rng)
        else:
            import random
            goal = (random.uniform(0, 36), random.uniform(0, 24))

        return goal, f"Mock goal {self.call_count}"

    def evaluate_attempt(
        self,
        trajectory_image: Image.Image,
        distance_to_goal: float,
        steps_taken: int,
    ) -> Tuple[int, str]:
        """Evaluate based on distance.

        Args:
            trajectory_image: Ignored
            distance_to_goal: Used to determine preference
            steps_taken: Ignored

        Returns:
            (preference, feedback) based on distance
        """
        self.call_count += 1

        if distance_to_goal < 0.5:
            return 1, "Mock: Goal reached successfully"
        else:
            return 0, f"Mock: Failed, distance={distance_to_goal:.2f}"

    def test_connection(self) -> bool:
        """Always returns True for mock."""
        return True


def create_client(
    api_key: Optional[str] = None,
    model_name: str = "gemini-2.0-flash",
    converter: Optional[CoordinateConverter] = None,
    use_mock: bool = False,
) -> GeminiClient:
    """Factory function to create appropriate client.

    Args:
        api_key: Google API key (required if not mock)
        model_name: Gemini model name
        converter: Coordinate converter
        use_mock: If True, return mock client for testing

    Returns:
        GeminiClient or MockGeminiClient instance
    """
    if use_mock:
        return MockGeminiClient(converter=converter)

    if api_key is None:
        import os
        api_key = os.environ.get("GOOGLE_API_KEY")

    if api_key is None:
        raise ValueError(
            "API key required. Set GOOGLE_API_KEY environment variable "
            "or pass api_key parameter."
        )

    return GeminiClient(
        api_key=api_key,
        model_name=model_name,
        converter=converter,
    )
