"""Flow matching utilities for generative action models.

This module provides:
- FlowMatchingSchedule: Linear interpolation schedule for flow matching
- Reuses DiffusionNormalizer from diffusion_utils for data normalization

Flow matching learns a velocity field v(x_t, t) that transports samples from
noise (t=0) to data (t=1) via the ODE: dx/dt = v(x, t).

Reference: π0 paper (arXiv:2410.24164)
"""

import flax.struct
import jax
import jax.numpy as jnp


class FlowMatchingSchedule(flax.struct.PyTreeNode):
    """Flow matching schedule with linear interpolation paths.

    Implements the conditional flow matching formulation from pi0:
    - Interpolation: x_τ = τ * x_1 + (1-τ) * ε  (where x_1 is data, ε is noise)
    - Target velocity: u = x_1 - ε
    - At τ=0: pure noise, at τ=1: clean data

    Attributes:
        num_timesteps: Number of discrete timesteps for training sampling.
        sigma_min: Minimum noise scale (for numerical stability).
    """

    num_timesteps: int = flax.struct.field(pytree_node=False)
    sigma_min: float = flax.struct.field(pytree_node=False, default=1e-4)

    @classmethod
    def create(cls, num_timesteps=100, sigma_min=1e-4):
        """Create a flow matching schedule.

        Args:
            num_timesteps: Number of discrete timesteps for training.
            sigma_min: Minimum noise scale for stability.

        Returns:
            FlowMatchingSchedule instance.
        """
        return cls(num_timesteps=num_timesteps, sigma_min=sigma_min)

    def sample_timesteps(self, rng, batch_size):
        """Sample random discrete timesteps τ ∈ {0, 1/T, 2/T, ..., (T-1)/T}.

        Timesteps are discretized to num_timesteps intervals.
        For example, with num_timesteps=100: τ ∈ {0.00, 0.01, 0.02, ..., 0.99}

        Args:
            rng: JAX random key.
            batch_size: Number of timesteps to sample.

        Returns:
            Timesteps of shape (batch_size,) in [0, 1).
        """
        # Sample discrete indices from 0 to num_timesteps-1
        indices = jax.random.randint(rng, (batch_size,), 0, self.num_timesteps)
        # Convert to continuous time in [0, 1)
        return indices.astype(jnp.float32) / self.num_timesteps

    def interpolate(self, x_1, noise, tau):
        """Compute noisy sample x_τ via linear interpolation.

        x_τ = τ * x_1 + (1-τ) * ε

        Args:
            x_1: Clean data of shape (batch, ...).
            noise: Noise ε of same shape as x_1.
            tau: Timesteps τ of shape (batch,).

        Returns:
            Interpolated sample x_τ of same shape as x_1.
        """
        # Reshape tau for broadcasting
        tau_expanded = tau
        while len(tau_expanded.shape) < len(x_1.shape):
            tau_expanded = tau_expanded[..., None]

        return tau_expanded * x_1 + (1 - tau_expanded) * noise

    def get_velocity_target(self, x_1, noise):
        """Compute target velocity field u = x_1 - ε.

        The optimal transport velocity field for linear interpolation.

        Args:
            x_1: Clean data of shape (batch, ...).
            noise: Noise ε of same shape as x_1.

        Returns:
            Target velocity of same shape as x_1.
        """
        return x_1 - noise

    def euler_step(self, x_t, velocity, tau, delta_tau):
        """Single Euler integration step.

        x_{τ+δ} = x_τ + δ * v(x_τ, τ)

        Args:
            x_t: Current sample at time τ.
            velocity: Predicted velocity v(x_τ, τ).
            tau: Current time (unused but kept for API consistency).
            delta_tau: Step size δ.

        Returns:
            Updated sample x_{τ+δ}.
        """
        return x_t + delta_tau * velocity

    def sample(self, velocity_fn, shape, rng, num_steps=10):
        """Generate samples via Euler integration.

        Integrates from τ=0 (noise) to τ=1 (data).

        Args:
            velocity_fn: Function (x, tau) -> velocity prediction.
            shape: Shape of samples to generate.
            rng: JAX random key.
            num_steps: Number of Euler integration steps.

        Returns:
            Generated samples of the given shape.
        """
        # Start from pure noise
        x = jax.random.normal(rng, shape)

        # Euler integration from t=0 to t=1
        delta_tau = 1.0 / num_steps

        def step_fn(carry, step_idx):
            x = carry
            tau = step_idx * delta_tau

            # Get velocity at current point
            velocity = velocity_fn(x, tau)

            # Euler step
            x_next = self.euler_step(x, velocity, tau, delta_tau)

            return x_next, None

        x_final, _ = jax.lax.scan(
            step_fn,
            x,
            jnp.arange(num_steps),
        )

        return x_final
