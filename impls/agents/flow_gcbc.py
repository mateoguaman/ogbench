"""Flow Matching Goal-Conditioned Behavioral Cloning (GCBC) agent.

This agent uses flow matching to generate action sequences conditioned on
observations and waypoint coordinates (x,y), following the pi0 paper approach.
Supports conditioning on multiple trajectory waypoints for path-following tasks.

Flow matching learns a velocity field that transports samples from noise to data
via optimal transport paths, offering simpler training and faster inference
compared to diffusion models.

Reference: π0 paper (arXiv:2410.24164)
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
from utils.flow_matching_utils import FlowMatchingSchedule
from utils.diffusion_utils import DiffusionNormalizer
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field


class FlowGCBCAgent(flax.struct.PyTreeNode):
    """Flow matching goal-conditioned behavioral cloning agent.

    This agent learns a velocity field to transport noise to action sequences
    conditioned on observation history and multiple trajectory waypoints (x,y coordinates each).
    """

    rng: Any
    network: Any
    target_network: Any  # EMA network for inference
    normalizer: DiffusionNormalizer
    flow_schedule: FlowMatchingSchedule
    config: Any = nonpytree_field()

    def flow_loss(self, batch, grad_params, rng):
        """Compute the flow matching training loss.

        Loss: E[||v_θ(x_τ, τ) - (x_1 - ε)||²]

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

        # Get action sequences (x_1 = clean data)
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
        actions_norm = self.normalizer.normalize_action(actions)  # x_1

        # Build global conditioning: concat(obs_flat, waypoints_flat)
        global_cond = jnp.concatenate([obs_norm, waypoints_norm], axis=-1)

        # Sample random timesteps τ ∈ [0, 1)
        batch_size = actions.shape[0]
        tau = self.flow_schedule.sample_timesteps(timestep_rng, batch_size)

        # Sample noise ε ~ N(0, I)
        noise = jax.random.normal(noise_rng, actions_norm.shape)

        # Compute interpolated sample: x_τ = τ * x_1 + (1-τ) * ε
        x_tau = self.flow_schedule.interpolate(actions_norm, noise, tau)

        # Compute target velocity: u = x_1 - ε
        velocity_target = self.flow_schedule.get_velocity_target(actions_norm, noise)

        # Predict velocity v_θ(x_τ, τ)
        # Note: We pass tau as the "timestep" to the network
        # The network expects integer timesteps, so we scale tau to [0, num_timesteps)
        timesteps_scaled = (tau * self.flow_schedule.num_timesteps).astype(jnp.int32)
        predicted_velocity = self.network.select('flow')(
            x_tau, timesteps_scaled, global_cond, params=grad_params
        )

        # MSE loss: ||v_θ - u||²
        loss = jnp.mean((predicted_velocity - velocity_target) ** 2)

        info = {
            'flow_loss': loss,
            'velocity_target_mean': jnp.mean(velocity_target),
            'velocity_target_std': jnp.std(velocity_target),
            'velocity_pred_mean': jnp.mean(predicted_velocity),
            'velocity_pred_std': jnp.std(predicted_velocity),
            'tau_mean': jnp.mean(tau),
        }

        return loss, info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, flow_rng = jax.random.split(rng)
        loss, flow_info = self.flow_loss(batch, grad_params, flow_rng)
        for k, v in flow_info.items():
            info[f'flow/{k}'] = v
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
        """Sample actions using Euler integration of the learned velocity field.

        Integrates from τ=0 (noise) to τ=1 (data).

        Args:
            observations: Current observations of shape (batch, obs_dim) or (obs_dim,).
            goals: Goal observations of shape (batch, goal_obs_dim) or (goal_obs_dim,).
            seed: Random seed for initial noise sampling.
            temperature: Sampling temperature (scales initial noise).
            num_inference_steps: Number of Euler integration steps (default: 10).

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
            num_waypoints = self.config.get('num_waypoints')
            raise ValueError(f"Multiple waypoints not supported for sampling. Got {goals.shape[-1]} waypoints, expected {num_waypoints*self.config['waypoint_dim']}")
            waypoints_flat = goals[:, :num_waypoints*self.config['waypoint_dim']]

        # Normalize
        obs_norm = self.normalizer.normalize_obs(obs_flat)
        waypoints_norm = self.normalizer.normalize_goal(waypoints_flat)

        # Build global conditioning
        global_cond = jnp.concatenate([obs_norm, waypoints_norm], axis=-1)

        # Determine number of inference steps
        if num_inference_steps is None:
            num_inference_steps = self.config['num_inference_steps']

        # Start from noise (τ=0)
        if seed is not None:
            x = jax.random.normal(seed, (batch_size, horizon, action_dim))
        else:
            print("No seed provided for sampling")
            # Deterministic initialization for reproducibility
            x = jnp.zeros((batch_size, horizon, action_dim))

        # Euler integration from τ=0 to τ=1
        delta_tau = 1.0 / num_inference_steps

        def euler_step_fn(carry, step_idx):
            x = carry
            tau = step_idx * delta_tau

            # Scale tau to integer timestep for network
            timestep = (tau * self.flow_schedule.num_timesteps).astype(jnp.int32)

            # Predict velocity using target (EMA) network
            velocity = self.target_network.select('flow')(
                x, jnp.full((batch_size,), timestep), global_cond
            )

            # Euler step: x_{τ+δ} = x_τ + δ * v(x_τ, τ)
            x_next = x + delta_tau * velocity

            return x_next, None

        # Run Euler integration
        x, _ = jax.lax.scan(
            euler_step_fn,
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
            FlowGCBCAgent instance.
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

        global_cond_dim = obs_dim * n_obs_steps + waypoint_dim * num_waypoints

        # Create flow network (supports UNet or DiT architectures)
        network_type = config.get('network_type', 'unet')

        if network_type == 'unet':
            # Original U-Net architecture
            flow_def = ConditionalUnet1D(
                action_dim=action_dim,
                down_dims=tuple(config.get('down_dims', (256, 512, 1024))),
                kernel_size=config.get('kernel_size', 5),
                n_groups=config.get('n_groups', 8),
                cond_predict_scale=config.get('cond_predict_scale', True),
                diffusion_step_embed_dim=config.get('flow_step_embed_dim', 256),
            )
        elif network_type == 'dit':
            # DiT (Diffusion Transformer) architecture
            flow_def = DiT1D(
                action_dim=action_dim,
                hidden_size=config.get('dit_hidden_size', 384),
                depth=config.get('dit_depth', 12),
                num_heads=config.get('dit_num_heads', 6),
                mlp_ratio=config.get('dit_mlp_ratio', 4.0),
                patch_size=config.get('dit_patch_size', 4),
                learn_sigma=False,  # Not used in flow matching
            )
        else:
            raise ValueError(f"Unknown network_type: {network_type}. Choose 'unet' or 'dit'.")

        print(f"Flow network: {flow_def}")

        # Example inputs for initialization
        ex_noisy_actions = jnp.zeros((1, horizon, action_dim))
        ex_timesteps = jnp.zeros((1,), dtype=jnp.int32)
        ex_global_cond = jnp.zeros((1, global_cond_dim))

        network_info = dict(
            flow=(flow_def, (ex_noisy_actions, ex_timesteps, ex_global_cond)),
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

        # Create flow matching schedule
        flow_schedule = FlowMatchingSchedule.create(
            num_timesteps=config.get('num_train_timesteps', 100),
            timestep_sampler=config.get('timestep_sampler', 'beta'),
            logit_normal_loc=config.get('logit_normal_loc', 0.0),
            logit_normal_scale=config.get('logit_normal_scale', 1.0),
            mode_scale=config.get('mode_scale', 1.0),
            beta_alpha=config.get('beta_alpha', 1.5),
            beta_beta=config.get('beta_beta', 1.0),
            beta_s=config.get('beta_s', 0.999),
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
            flow_schedule=flow_schedule,
            config=flax.core.FrozenDict(**config),
        )


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters
            agent_name='flow_gcbc',

            # Optimization
            lr=1e-4,
            weight_decay=1e-6,
            batch_size=512,
            use_ema=True,
            ema_decay=0.75,

            # Temporal structure
            horizon=16,         # Action prediction horizon
            n_obs_steps=1,      # Observation history (1 = no history)
            n_action_steps=8,   # Actions to execute before replanning

            # Flow matching
            num_train_timesteps=100,
            num_inference_steps=10,

            # Timestep sampling strategy: 'uniform', 'logit_normal', 'mode', 'cosmap', or 'beta'
            timestep_sampler='beta',
            # Logit-normal parameters
            logit_normal_loc=0.0,
            logit_normal_scale=1.0,
            # Mode sampling parameter
            mode_scale=1.0,
            # Beta distribution parameters (default: α=1.5, β=1.0, s=0.999)
            beta_alpha=1.5,
            beta_beta=1.0,
            beta_s=0.999,

            # Network architecture: 'unet' or 'dit'
            network_type='dit',

            # U-Net architecture (used when network_type='unet')
            down_dims=(256, 512, 1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            flow_step_embed_dim=256,

            # DiT architecture (used when network_type='dit')
            dit_hidden_size=256,    # Transformer hidden dimension
            dit_depth=12,           # Number of transformer blocks
            dit_num_heads=16,        # Number of attention heads
            dit_mlp_ratio=4.0,      # MLP hidden dim = hidden_size * mlp_ratio
            dit_patch_size=4,       # Patch size (horizon must be divisible by this)

            # Waypoint conditioning
            # Set num_waypoints > 1 to condition on multiple trajectory points
            # Waypoints are uniformly distributed from current state to goal
            waypoint_dim=2,     # Dimension per waypoint (2 for x,y coordinates)
            num_waypoints=1,    # Number of waypoints (1 = single goal, 3+ = trajectory conditioning)

            # Action output
            return_all_actions=False,  # Return only first action for eval compatibility

            # Dataset
            dataset_class='FlowGCDataset',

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
            frame_stack=None,  # Number of frames to stack (None for no stacking)

            # Unused but needed for compatibility
            discrete=False,
            encoder=None,  # Visual encoder name (None for state-based)
        )
    )
    return config
