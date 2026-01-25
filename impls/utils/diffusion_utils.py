"""Diffusion utilities for noise scheduling and data normalization.

This module provides:
- DDPMSchedule: Noise schedule with forward diffusion and denoising steps
- DiffusionNormalizer: Normalize observations, actions, and goals for diffusion
"""

import flax.struct
import jax.numpy as jnp
import numpy as np


class DDPMSchedule(flax.struct.PyTreeNode):
    """DDPM noise schedule for diffusion models.

    Implements the forward diffusion process and denoising steps (DDPM and DDIM).

    Attributes:
        betas: Beta schedule of shape (num_timesteps,).
        alphas: 1 - betas.
        alphas_cumprod: Cumulative product of alphas.
        sqrt_alphas_cumprod: Square root of alphas_cumprod.
        sqrt_one_minus_alphas_cumprod: Square root of (1 - alphas_cumprod).
        sqrt_recip_alphas: 1 / sqrt(alphas).
        posterior_variance: Variance for posterior q(x_{t-1}|x_t, x_0).
    """

    betas: jnp.ndarray
    alphas: jnp.ndarray
    alphas_cumprod: jnp.ndarray
    sqrt_alphas_cumprod: jnp.ndarray
    sqrt_one_minus_alphas_cumprod: jnp.ndarray
    sqrt_recip_alphas: jnp.ndarray
    posterior_variance: jnp.ndarray
    num_timesteps: int = flax.struct.field(pytree_node=False)

    @classmethod
    def create(cls, num_timesteps=100, beta_schedule='squaredcos_cap_v2', beta_start=0.0001, beta_end=0.02):
        """Create a noise schedule.

        Args:
            num_timesteps: Number of diffusion timesteps.
            beta_schedule: Schedule type ('linear', 'squaredcos_cap_v2').
            beta_start: Starting beta value (for linear schedule).
            beta_end: Ending beta value (for linear schedule).

        Returns:
            DDPMSchedule instance.
        """
        if beta_schedule == 'linear':
            betas = jnp.linspace(beta_start, beta_end, num_timesteps)
        elif beta_schedule == 'squaredcos_cap_v2':
            # Cosine schedule from "Improved DDPM" paper
            steps = num_timesteps + 1
            s = 0.008  # Small offset to prevent beta from being too small
            t = jnp.linspace(0, num_timesteps, steps) / num_timesteps
            alphas_cumprod = jnp.cos((t + s) / (1 + s) * jnp.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
            betas = jnp.clip(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f'Unknown beta schedule: {beta_schedule}')

        alphas = 1.0 - betas
        alphas_cumprod = jnp.cumprod(alphas)
        sqrt_alphas_cumprod = jnp.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = jnp.sqrt(1.0 - alphas_cumprod)
        sqrt_recip_alphas = 1.0 / jnp.sqrt(alphas)

        # Posterior variance for q(x_{t-1}|x_t, x_0)
        alphas_cumprod_prev = jnp.concatenate([jnp.array([1.0]), alphas_cumprod[:-1]])
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        # Clip to avoid NaN at t=0
        posterior_variance = jnp.clip(posterior_variance, 1e-20, None)

        return cls(
            betas=betas,
            alphas=alphas,
            alphas_cumprod=alphas_cumprod,
            sqrt_alphas_cumprod=sqrt_alphas_cumprod,
            sqrt_one_minus_alphas_cumprod=sqrt_one_minus_alphas_cumprod,
            sqrt_recip_alphas=sqrt_recip_alphas,
            posterior_variance=posterior_variance,
            num_timesteps=num_timesteps,
        )

    def add_noise(self, x_0, noise, timesteps):
        """Add noise to x_0 according to the forward diffusion process.

        q(x_t | x_0) = N(sqrt(alpha_cumprod_t) * x_0, (1 - alpha_cumprod_t) * I)

        Args:
            x_0: Clean data of shape (batch, ...).
            noise: Noise of same shape as x_0.
            timesteps: Timesteps of shape (batch,).

        Returns:
            Noisy data x_t of same shape as x_0.
        """
        sqrt_alpha_cumprod = self.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha_cumprod = self.sqrt_one_minus_alphas_cumprod[timesteps]

        # Reshape for broadcasting
        while len(sqrt_alpha_cumprod.shape) < len(x_0.shape):
            sqrt_alpha_cumprod = sqrt_alpha_cumprod[..., None]
            sqrt_one_minus_alpha_cumprod = sqrt_one_minus_alpha_cumprod[..., None]

        return sqrt_alpha_cumprod * x_0 + sqrt_one_minus_alpha_cumprod * noise

    def ddpm_step(self, model_output, timestep, x_t, rng):
        """Single DDPM denoising step.

        Args:
            model_output: Predicted noise from the model.
            timestep: Current timestep (scalar).
            x_t: Current noisy sample.
            rng: JAX random key.

        Returns:
            Denoised sample x_{t-1}.
        """
        import jax.random

        alpha = self.alphas[timestep]
        alpha_cumprod = self.alphas_cumprod[timestep]
        sqrt_one_minus_alpha_cumprod = self.sqrt_one_minus_alphas_cumprod[timestep]
        sqrt_recip_alpha = self.sqrt_recip_alphas[timestep]
        posterior_var = self.posterior_variance[timestep]

        # Predict x_0 mean
        pred_mean = sqrt_recip_alpha * (x_t - (1 - alpha) / sqrt_one_minus_alpha_cumprod * model_output)

        # Add noise (except at t=0)
        noise = jax.random.normal(rng, x_t.shape)
        x_prev = pred_mean + jnp.where(timestep > 0, jnp.sqrt(posterior_var) * noise, 0.0)

        return x_prev

    def ddim_step(self, model_output, timestep, x_t, eta=0.0, prev_timestep=None):
        """Single DDIM denoising step.

        DDIM allows for deterministic sampling (eta=0) or stochastic (eta=1 gives DDPM).

        Args:
            model_output: Predicted noise from the model.
            timestep: Current timestep (scalar).
            x_t: Current noisy sample.
            eta: DDIM eta parameter (0 for deterministic, 1 for stochastic like DDPM).
            prev_timestep: Previous timestep (scalar) for strided sampling.
                           If None, defaults to timestep - 1.

        Returns:
            Denoised sample x_{t-1}.
        """
        if prev_timestep is None:
            prev_timestep = timestep - 1

        alpha_cumprod = self.alphas_cumprod[timestep]
        # Handle prev_timestep < 0 case (t=0 -> prev=-1) by using alpha=1.0
        alpha_cumprod_prev = jnp.where(
            prev_timestep >= 0, self.alphas_cumprod[prev_timestep], jnp.array(1.0)
        )

        sqrt_alpha_cumprod = jnp.sqrt(alpha_cumprod)
        sqrt_one_minus_alpha_cumprod = jnp.sqrt(1.0 - alpha_cumprod)

        # Predict x_0 from noise prediction
        pred_x0 = (x_t - sqrt_one_minus_alpha_cumprod * model_output) / sqrt_alpha_cumprod
        # Clip prediction to valid range
        pred_x0 = jnp.clip(pred_x0, -1.0, 1.0)

        # Compute DDIM coefficient
        sqrt_alpha_cumprod_prev = jnp.sqrt(alpha_cumprod_prev)
        sqrt_one_minus_alpha_cumprod_prev = jnp.sqrt(1.0 - alpha_cumprod_prev)

        # Direction pointing to x_t
        pred_dir = sqrt_one_minus_alpha_cumprod_prev * model_output

        # Compute x_{t-1}
        x_prev = sqrt_alpha_cumprod_prev * pred_x0 + pred_dir

        return x_prev


class DiffusionNormalizer(flax.struct.PyTreeNode):
    """Normalizer for diffusion policy.

    Normalizes observations, actions, and goals to approximately [-1, 1] using
    Gaussian normalization (subtract mean, divide by std).

    Attributes:
        obs_mean: Mean of observations.
        obs_std: Standard deviation of observations.
        action_mean: Mean of actions.
        action_std: Standard deviation of actions.
        goal_mean: Mean of goals (x,y coordinates).
        goal_std: Standard deviation of goals.
    """

    obs_mean: jnp.ndarray
    obs_std: jnp.ndarray
    action_mean: jnp.ndarray
    action_std: jnp.ndarray
    goal_mean: jnp.ndarray
    goal_std: jnp.ndarray

    @classmethod
    def create_from_dataset(cls, dataset, config):
        """Create normalizer from dataset statistics.

        Args:
            dataset: Dataset object with 'observations' and 'actions' keys.
            config: Config dict with 'waypoint_dim' and 'num_waypoints' specifying waypoint dimensions.
                    Falls back to 'goal_dim' for backward compatibility.

        Returns:
            DiffusionNormalizer instance.
        """
        observations = dataset['observations']
        actions = dataset['actions']

        # Support both new waypoint config and legacy goal_dim
        waypoint_dim = config.get('waypoint_dim', config.get('goal_dim', 2))
        num_waypoints = config.get('num_waypoints', 1)

        # Compute statistics
        obs_mean = np.mean(observations, axis=0)
        obs_std = np.std(observations, axis=0) + 1e-6

        action_mean = np.mean(actions, axis=0)
        action_std = np.std(actions, axis=0) + 1e-6

        # Waypoints are first waypoint_dim elements of observations
        # We compute statistics for a single waypoint and tile them for all waypoints
        single_waypoint = observations[:, :waypoint_dim]
        single_waypoint_mean = np.mean(single_waypoint, axis=0)
        single_waypoint_std = np.std(single_waypoint, axis=0) + 1e-6

        # Tile the statistics for all waypoints
        goal_mean = np.tile(single_waypoint_mean, num_waypoints)
        goal_std = np.tile(single_waypoint_std, num_waypoints)

        return cls(
            obs_mean=jnp.array(obs_mean),
            obs_std=jnp.array(obs_std),
            action_mean=jnp.array(action_mean),
            action_std=jnp.array(action_std),
            goal_mean=jnp.array(goal_mean),
            goal_std=jnp.array(goal_std),
        )

    def normalize_obs(self, obs):
        """Normalize observations."""
        return (obs - self.obs_mean) / self.obs_std

    def unnormalize_obs(self, obs):
        """Unnormalize observations."""
        return obs * self.obs_std + self.obs_mean

    def normalize_action(self, action):
        """Normalize actions."""
        return (action - self.action_mean) / self.action_std

    def unnormalize_action(self, action):
        """Unnormalize actions."""
        return action * self.action_std + self.action_mean

    def normalize_goal(self, goal):
        """Normalize goals (x,y coordinates)."""
        return (goal - self.goal_mean) / self.goal_std

    def unnormalize_goal(self, goal):
        """Unnormalize goals."""
        return goal * self.goal_std + self.goal_mean
