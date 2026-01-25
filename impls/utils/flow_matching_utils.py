"""Flow matching utilities for generative action models.

This module provides:
- FlowMatchingSchedule: Linear interpolation schedule for flow matching with 5 timestep sampling strategies
- Reuses DiffusionNormalizer from diffusion_utils for data normalization

Flow matching learns a velocity field v(x_t, t) that transports samples from
noise (t=0) to data (t=1) via the ODE: dx/dt = v(x, t).

Timestep Sampling Strategies:
1. Uniform: τ ~ Uniform[0, 1) - straightforward baseline
2. Logit-Normal: τ = sigmoid(N(loc, scale^2)) - emphasizes intermediate timesteps
3. Mode: Controls emphasis on midpoint vs endpoints via scale parameter
4. CosMap: Adapts cosine schedule from diffusion models
5. Beta: p(τ) = Beta((s-τ)/s; α, β) with τ = s(1-v) - emphasizes early/intermediate, allows 1000+ steps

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
        timestep_sampler: Which sampling strategy to use: 'uniform', 'logit_normal',
                         'mode', 'cosmap', or 'beta'.
        logit_normal_loc: Location parameter for logit-normal distribution (default: 0.0).
        logit_normal_scale: Scale parameter for logit-normal distribution (default: 1.0).
        mode_scale: Scale parameter for mode sampling (default: 1.0).
        beta_alpha: Alpha parameter for beta distribution (default: 1.5).
        beta_beta: Beta parameter for beta distribution (default: 1.0).
        beta_s: Upper bound s for beta distribution (default: 0.999).
    """

    num_timesteps: int = flax.struct.field(pytree_node=False)
    sigma_min: float = flax.struct.field(pytree_node=False, default=1e-4)
    timestep_sampler: str = flax.struct.field(pytree_node=False, default='uniform')
    logit_normal_loc: float = flax.struct.field(pytree_node=False, default=0.0)
    logit_normal_scale: float = flax.struct.field(pytree_node=False, default=1.0)
    mode_scale: float = flax.struct.field(pytree_node=False, default=1.0)
    beta_alpha: float = flax.struct.field(pytree_node=False, default=1.5)
    beta_beta: float = flax.struct.field(pytree_node=False, default=1.0)
    beta_s: float = flax.struct.field(pytree_node=False, default=0.999)

    @classmethod
    def create(
        cls,
        num_timesteps=100,
        sigma_min=1e-4,
        timestep_sampler='uniform',
        logit_normal_loc=0.0,
        logit_normal_scale=1.0,
        mode_scale=1.0,
        beta_alpha=1.5,
        beta_beta=1.0,
        beta_s=0.999,
    ):
        """Create a flow matching schedule.

        Args:
            num_timesteps: Number of discrete timesteps for training.
            sigma_min: Minimum noise scale for stability.
            timestep_sampler: Sampling strategy ('uniform', 'logit_normal', 'mode', 'cosmap', 'beta').
            logit_normal_loc: Location parameter for logit-normal (default: 0.0).
            logit_normal_scale: Scale parameter for logit-normal (default: 1.0).
            mode_scale: Scale parameter for mode sampling (default: 1.0).
            beta_alpha: Alpha parameter for beta distribution (default: 1.5).
            beta_beta: Beta parameter for beta distribution (default: 1.0).
            beta_s: Upper bound s for beta distribution (default: 0.999).

        Returns:
            FlowMatchingSchedule instance.
        """

        print(f"Creating flow matching schedule with:")
        print(f"  num_timesteps: {num_timesteps}")
        print(f"  sigma_min: {sigma_min}")
        print(f"  timestep_sampler: {timestep_sampler}")
        print(f"  logit_normal_loc: {logit_normal_loc}")
        print(f"  logit_normal_scale: {logit_normal_scale}")
        print(f"  mode_scale: {mode_scale}")
        print(f"  beta_alpha: {beta_alpha}")
        print(f"  beta_beta: {beta_beta}")
        print(f"  beta_s: {beta_s}")
        return cls(
            num_timesteps=num_timesteps,
            sigma_min=sigma_min,
            timestep_sampler=timestep_sampler,
            logit_normal_loc=logit_normal_loc,
            logit_normal_scale=logit_normal_scale,
            mode_scale=mode_scale,
            beta_alpha=beta_alpha,
            beta_beta=beta_beta,
            beta_s=beta_s,
        )

    def sample_timesteps(self, rng, batch_size):
        """Sample random timesteps τ using the configured sampling strategy.

        Args:
            rng: JAX random key.
            batch_size: Number of timesteps to sample.

        Returns:
            Timesteps of shape (batch_size,) in [0, 1).
        """
        if self.timestep_sampler == 'uniform':
            return self._sample_uniform(rng, batch_size)
        elif self.timestep_sampler == 'logit_normal':
            return self._sample_logit_normal(rng, batch_size)
        elif self.timestep_sampler == 'mode':
            return self._sample_mode(rng, batch_size)
        elif self.timestep_sampler == 'cosmap':
            return self._sample_cosmap(rng, batch_size)
        elif self.timestep_sampler == 'beta':
            return self._sample_beta(rng, batch_size)
        else:
            raise ValueError(f"Unknown timestep_sampler: {self.timestep_sampler}")

    def _sample_uniform(self, rng, batch_size):
        """(1) Uniform sampling: τ ~ Uniform[0, 1).

        Straightforward baseline that samples timesteps uniformly.

        Args:
            rng: JAX random key.
            batch_size: Number of timesteps to sample.

        Returns:
            Timesteps of shape (batch_size,) in [0, 1).
        """
        return jax.random.uniform(rng, (batch_size,), minval=0.0, maxval=1.0)

    def _sample_logit_normal(self, rng, batch_size):
        """(2) Logit-normal sampling: emphasizes intermediate timesteps.

        Uses a logit-normal distribution with tunable location (loc) and scale parameters.
        The logit-normal distribution is created by applying sigmoid to a normal distribution.

        τ = sigmoid(N(loc, scale^2))

        This distribution emphasizes intermediate timesteps when loc=0, and can be skewed
        using different loc values.

        Args:
            rng: JAX random key.
            batch_size: Number of timesteps to sample.

        Returns:
            Timesteps of shape (batch_size,) in (0, 1).
        """
        # Sample from normal distribution
        normal_samples = jax.random.normal(rng, (batch_size,))
        # Apply location and scale
        normal_samples = self.logit_normal_loc + self.logit_normal_scale * normal_samples
        # Apply sigmoid to get logit-normal samples in (0, 1)
        tau = jax.nn.sigmoid(normal_samples)
        return tau

    def _sample_mode(self, rng, batch_size):
        """(3) Mode sampling: controls emphasis on midpoint vs endpoints.

        Uses a scale parameter s to control whether to favor midpoint or endpoints.

        τ = 1 - (1 - 2|u - 0.5|)^s / 2^(s-1)

        where u ~ Uniform[0, 1]. When s > 1, favors endpoints; when s < 1, favors midpoint.

        Args:
            rng: JAX random key.
            batch_size: Number of timesteps to sample.

        Returns:
            Timesteps of shape (batch_size,) in [0, 1].
        """
        # Sample uniform random variables
        u = jax.random.uniform(rng, (batch_size,), minval=0.0, maxval=1.0)

        # Apply mode sampling transformation
        # τ = 1 - (1 - 2|u - 0.5|)^s / 2^(s-1)
        centered = jnp.abs(u - 0.5)  # Distance from center
        transformed = 1.0 - 2.0 * centered  # In [0, 1]
        scaled = jnp.power(transformed, self.mode_scale)
        tau = 1.0 - scaled / jnp.power(2.0, self.mode_scale - 1.0)

        return tau

    def _sample_cosmap(self, rng, batch_size):
        """(4) CosMap sampling: adapts cosine schedule from diffusion models.

        Applies a cosine mapping function to uniform samples to create a schedule
        that emphasizes certain timesteps based on the cosine curve.

        τ = arccos(1 - 2u) / π

        where u ~ Uniform[0, 1]. This creates a distribution that changes density
        according to a cosine schedule.

        Args:
            rng: JAX random key.
            batch_size: Number of timesteps to sample.

        Returns:
            Timesteps of shape (batch_size,) in [0, 1].
        """
        # Sample uniform random variables
        u = jax.random.uniform(rng, (batch_size,), minval=0.0, maxval=1.0)

        # Apply cosine mapping: τ = arccos(1 - 2u) / π
        # This maps uniform samples to follow a cosine schedule
        tau = jnp.arccos(1.0 - 2.0 * u) / jnp.pi

        return tau

    def _sample_beta(self, rng, batch_size):
        """(5) Beta distribution sampling with upper bound transformation.

        Implements p(τ) = Beta((s-τ)/s; α, β) where:
        - v ~ Beta(α, β)
        - τ = s(1 - v)

        This formulation ensures τ ∈ [0, s] and allows for δ > 1/(s*1000) integration steps.
        Default parameters (α=1.5, β=1.0, s=0.999) create a distribution that:
        - Has mean τ ≈ 0.40, emphasizing early/intermediate timesteps
        - Allows up to 1000 integration steps (δ > 1/1000)
        - Avoids τ=1 exactly for numerical stability

        Shape parameters effects on τ distribution:
        - α = β = 1: uniform on [0, s]
        - α > β: v skewed toward 1 → τ skewed toward 0 (noise region)
        - α < β: v skewed toward 0 → τ skewed toward s (data region)

        With defaults (α=1.5, β=1.0):
        - Beta(1.5, 1.0) favors v→1, so τ = s(1-v) favors smaller τ values
        - This emphasizes learning the difficult early/intermediate timesteps

        Args:
            rng: JAX random key.
            batch_size: Number of timesteps to sample.

        Returns:
            Timesteps of shape (batch_size,) in [0, s].
        """
        # Sample v ~ Beta(α, β)
        v = jax.random.beta(rng, self.beta_alpha, self.beta_beta, (batch_size,))

        # Transform: τ = s(1 - v)
        tau = self.beta_s * (1.0 - v)

        return tau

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
