"""Diffusion-based Goal-Conditioned Behavioral Cloning (GCBC) agent.

This agent uses a diffusion policy to generate action sequences conditioned on
observations and waypoint coordinates (x,y), following the Diffusion Policy paper.
Supports conditioning on multiple trajectory waypoints for path-following tasks.
"""

from typing import Any
from functools import partial

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.diffusion_networks import ConditionalUnet1D
from utils.dit_networks import DiT1D
from utils.diffusion_utils import DDPMSchedule, DiffusionNormalizer
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field


class DiffusionGCBCAgent(flax.struct.PyTreeNode):
    """Diffusion-based goal-conditioned behavioral cloning agent.

    This agent learns to denoise action sequences conditioned on observation
    history and multiple trajectory waypoints (x,y coordinates each).
    """

    rng: Any
    network: Any
    target_network: Any  # EMA network for inference
    normalizer: DiffusionNormalizer
    noise_schedule: DDPMSchedule
    config: Any = nonpytree_field()

    def diffusion_loss(self, batch, grad_params, rng):
        """Compute the diffusion training loss.

        Args:
            batch: Batch containing observations, actions, goals.
            grad_params: Parameters to compute gradients for.
            rng: Random key.

        Returns:
            Tuple of (loss, info_dict).
        """
        rng, noise_rng, timestep_rng = jax.random.split(rng, 3)

        # Get batch data
        if 'obs_history' in batch:
            # Use observation history if available
            obs_history = batch['obs_history']  # (batch, n_obs_steps, obs_dim)
            # Flatten observation history
            batch_size = obs_history.shape[0]
            obs_flat = obs_history.reshape(batch_size, -1)
        else:
            # Single observation
            obs_flat = batch['observations']

        # Get action sequences
        if 'action_sequences' in batch:
            actions = batch['action_sequences']  # (batch, horizon, action_dim)
        else:
            # Single action - expand to sequence
            actions = batch['actions'][:, None, :]  # (batch, 1, action_dim)

        # Multiple waypoints: (batch, num_waypoints, 2)
        waypoints = batch['waypoints']
        # Flatten waypoints: (batch, num_waypoints * 2)
        waypoints_flat = waypoints.reshape(batch_size, -1)

        # Normalize
        obs_norm = self.normalizer.normalize_obs(obs_flat)
        waypoints_norm = self.normalizer.normalize_goal(waypoints_flat)
        actions_norm = self.normalizer.normalize_action(actions)

        # Build global conditioning: concat(obs_flat, waypoints_flat)
        global_cond = jnp.concatenate([obs_norm, waypoints_norm], axis=-1)

        # Sample random timesteps
        batch_size = actions.shape[0]
        timesteps = jax.random.randint(
            timestep_rng, (batch_size,), 0, self.noise_schedule.num_timesteps
        )

        # Sample noise
        noise = jax.random.normal(noise_rng, actions_norm.shape)

        # Add noise to actions
        noisy_actions = self.noise_schedule.add_noise(actions_norm, noise, timesteps)

        # Predict noise
        predicted_noise = self.network.select('diffusion')(
            noisy_actions, timesteps, global_cond, params=grad_params
        )

        # MSE loss
        loss = jnp.mean((predicted_noise - noise) ** 2)

        info = {
            'diffusion_loss': loss,
            'noise_mean': jnp.mean(noise),
            'noise_std': jnp.std(noise),
            'pred_mean': jnp.mean(predicted_noise),
            'pred_std': jnp.std(predicted_noise),
        }

        return loss, info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, diffusion_rng = jax.random.split(rng)
        loss, diffusion_info = self.diffusion_loss(batch, grad_params, diffusion_rng)
        for k, v in diffusion_info.items():
            info[f'diffusion/{k}'] = v
        info['loss'] = loss

        return loss, info

    def _update_ema(self, network, target_network, ema_decay):
        """Update EMA target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: ema_decay * tp + (1 - ema_decay) * p,
            network.params,
            target_network.params,
        )
        return target_network.replace(params=new_target_params)

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)

        # Update EMA target network
        new_target_network = self._update_ema(
            new_network, self.target_network, self.config['ema_decay']
        )

        return self.replace(
            network=new_network,
            target_network=new_target_network,
            rng=new_rng,
        ), info

    @partial(jax.jit, static_argnames=('num_inference_steps',))
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
        num_inference_steps=None,
    ):
        """Sample actions using DDIM denoising.

        Args:
            observations: Current observations of shape (batch, obs_dim) or (obs_dim,).
            goals: Goal observations of shape (batch, goal_obs_dim) or (goal_obs_dim,).
            seed: Random seed (unused for deterministic DDIM, but kept for API compatibility).
            temperature: Sampling temperature (unused, kept for API compatibility).

        Returns:
            Actions of shape (batch, action_dim) or (action_dim,).
        """
        # Handle single observation
        single_obs = observations.ndim == 1
        if single_obs:
            observations = observations[None, :]
            if goals is not None:
                goals = goals[None, :]

        batch_size = observations.shape[0]
        action_dim = self.config['action_dim']
        horizon = self.config['horizon']

        # Flatten observation (assuming single obs, no history for now at inference)
        obs_flat = observations


        if goals.shape[-1] == self.config['waypoint_dim']:
            # Single waypoint (backward compatibility)
            waypoints_flat = goals
        else:
            # Multiple waypoints: reshape to (batch, num_waypoints * waypoint_dim)
            num_waypoints = self.config.get('num_waypoints', 1)
            waypoints_flat = goals[:, :num_waypoints * self.config['waypoint_dim']]

        # Normalize
        obs_norm = self.normalizer.normalize_obs(obs_flat)
        waypoints_norm = self.normalizer.normalize_goal(waypoints_flat)

        # Build global conditioning
        global_cond = jnp.concatenate([obs_norm, waypoints_norm], axis=-1)

        # Start from pure noise
        if seed is not None:
            x = jax.random.normal(seed, (batch_size, horizon, action_dim))
        else:
            # Deterministic initialization for reproducibility
            x = jnp.zeros((batch_size, horizon, action_dim))

        # Determine number of inference steps
        if num_inference_steps is None:
             num_inference_steps = self.config['num_inference_steps']

        # DDIM denoising loop (using target network for inference)
        def ddim_step_fn(carry, t):
            x = carry
            
            # Calculate timesteps for strided sampling
            step_ratio = self.noise_schedule.num_timesteps // num_inference_steps
            timestep = self.noise_schedule.num_timesteps - 1 - t * step_ratio
            prev_timestep = timestep - step_ratio

            # Predict noise using target (EMA) network
            pred_noise = self.target_network.select('diffusion')(
                x, jnp.full((batch_size,), timestep), global_cond
            )

            # DDIM step (deterministic with eta=0)
            x_prev = self.noise_schedule.ddim_step(
                pred_noise, timestep, x, eta=0.0, prev_timestep=prev_timestep
            )
            return x_prev, None

        # Run denoising loop
        x, _ = jax.lax.scan(
            ddim_step_fn,
            x,
            jnp.arange(num_inference_steps),
        )

        # Unnormalize actions
        actions = self.normalizer.unnormalize_action(x)

        # Clip to valid range
        actions = jnp.clip(actions, -1.0, 1.0)

        # Return based on config
        if self.config.get('return_all_actions', False):
            # Return n_action_steps actions
            actions = actions[:, :self.config['n_action_steps'], :]
            if single_obs:
                actions = actions[0]  # (n_action_steps, action_dim)
        else:
            # Return only first action for compatibility with existing eval loop
            actions = actions[:, 0, :]
            if single_obs:
                actions = actions[0]  # (action_dim,)

        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.

        Returns:
            DiffusionGCBCAgent instance.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        # Infer dimensions
        obs_dim = ex_observations.shape[-1]
        action_dim = ex_actions.shape[-1]
        waypoint_dim = config.get('waypoint_dim', 2)  # x,y per waypoint
        num_waypoints = config.get('num_waypoints', 1)  # Number of trajectory points
        n_obs_steps = config.get('n_obs_steps', 1)
        horizon = config.get('horizon', 16)

        # Store dims in config for sample_actions
        config = dict(config)
        config['action_dim'] = action_dim
        config['obs_dim'] = obs_dim
        config['waypoint_dim'] = waypoint_dim
        config['num_waypoints'] = num_waypoints

        # Global conditioning dimension: flattened obs history + all waypoints
        global_cond_dim = obs_dim * n_obs_steps + waypoint_dim * num_waypoints

        # Create diffusion network (supports UNet or DiT architectures)
        network_type = config.get('network_type', 'unet')

        if network_type == 'unet':
            # Original U-Net architecture
            diffusion_def = ConditionalUnet1D(
                action_dim=action_dim,
                down_dims=tuple(config.get('down_dims', (256, 512, 1024))),
                kernel_size=config.get('kernel_size', 5),
                n_groups=config.get('n_groups', 8),
                cond_predict_scale=config.get('cond_predict_scale', True),
                diffusion_step_embed_dim=config.get('diffusion_step_embed_dim', 256),
            )
        elif network_type == 'dit':
            # DiT (Diffusion Transformer) architecture
            diffusion_def = DiT1D(
                action_dim=action_dim,
                hidden_size=config.get('dit_hidden_size', 384),
                depth=config.get('dit_depth', 12),
                num_heads=config.get('dit_num_heads', 6),
                mlp_ratio=config.get('dit_mlp_ratio', 4.0),
                patch_size=config.get('dit_patch_size', 4),
                learn_sigma=False,
            )
        else:
            raise ValueError(f"Unknown network_type: {network_type}. Choose 'unet' or 'dit'.")

        # Example inputs for initialization
        ex_noisy_actions = jnp.zeros((1, horizon, action_dim))
        ex_timesteps = jnp.zeros((1,), dtype=jnp.int32)
        ex_global_cond = jnp.zeros((1, global_cond_dim))

        network_info = dict(
            diffusion=(diffusion_def, (ex_noisy_actions, ex_timesteps, ex_global_cond)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)

        # Initialize network
        network_params = network_def.init(init_rng, **network_args)['params']

        # Optimizer with weight decay
        network_tx = optax.adamw(
            learning_rate=config.get('lr', 1e-4),
            weight_decay=config.get('weight_decay', 1e-6),
        )
        network = TrainState.create(network_def, network_params, tx=network_tx)

        # Create target network (EMA copy)
        target_network = TrainState.create(network_def, network_params, tx=None)

        # Create noise schedule
        noise_schedule = DDPMSchedule.create(
            num_timesteps=config.get('num_train_timesteps', 100),
            beta_schedule=config.get('beta_schedule', 'squaredcos_cap_v2'),
        )

        # Create normalizer (will be properly initialized by main.py with dataset stats)
        # For now, create with identity normalization
        normalizer = DiffusionNormalizer(
            obs_mean=jnp.zeros(obs_dim * n_obs_steps),
            obs_std=jnp.ones(obs_dim * n_obs_steps),
            action_mean=jnp.zeros(action_dim),
            action_std=jnp.ones(action_dim),
            goal_mean=jnp.zeros(waypoint_dim * num_waypoints),
            goal_std=jnp.ones(waypoint_dim * num_waypoints),
        )

        return cls(
            rng=rng,
            network=network,
            target_network=target_network,
            normalizer=normalizer,
            noise_schedule=noise_schedule,
            config=flax.core.FrozenDict(**config),
        )


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters
            agent_name='diffusion_gcbc',

            # Optimization
            lr=1e-4,
            weight_decay=1e-6,
            batch_size=256,
            use_ema=True,
            ema_decay=0.75,

            # Temporal structure
            horizon=16,         # Action prediction horizon
            n_obs_steps=1,      # Observation history (1 = no history)
            n_action_steps=8,   # Actions to execute before replanning

            # Diffusion (DP paper uses 100, not 1000!)
            num_train_timesteps=100,
            num_inference_steps=100,
            beta_schedule='squaredcos_cap_v2',
            prediction_type='epsilon',

            # Network architecture: 'unet' or 'dit'
            network_type='unet',

            # U-Net architecture (used when network_type='unet')
            down_dims=(256, 512, 1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            diffusion_step_embed_dim=256,

            # DiT architecture (used when network_type='dit')
            dit_hidden_size=384,    # Transformer hidden dimension
            dit_depth=12,           # Number of transformer blocks
            dit_num_heads=6,        # Number of attention heads
            dit_mlp_ratio=4.0,      # MLP hidden dim = hidden_size * mlp_ratio
            dit_patch_size=4,       # Patch size (horizon must be divisible by this)

            # Waypoint conditioning
            # Set num_waypoints > 1 to condition on multiple trajectory points
            # Waypoints are uniformly distributed from current state to goal
            waypoint_dim=2,     # Dimension per waypoint (2 for x,y coordinates)
            num_waypoints=3,    # Number of waypoints (1 = single goal, 3+ = trajectory conditioning)

            # Action output
            return_all_actions=False,  # Return only first action for eval compatibility

            # Dataset
            dataset_class='DiffusionGCDataset',

            # Compatibility with GCDataset
            discount=0.99,
            value_p_curgoal=0.0,
            value_p_trajgoal=1.0,
            value_p_randomgoal=0.0,
            value_geom_sample=False,
            actor_p_curgoal=0.0,
            actor_p_trajgoal=1.0,
            actor_p_randomgoal=0.0,
            actor_geom_sample=False,
            gc_negative=True,
            p_aug=0.0,
            frame_stack=ml_collections.config_dict.placeholder(int),

            # Unused but needed for compatibility
            discrete=False,
            encoder=ml_collections.config_dict.placeholder(str),
        )
    )
    return config
