"""Diffusion policy network components.

This module implements the Conditional 1D U-Net architecture for diffusion-based
action prediction, following the Diffusion Policy paper architecture.
"""

from typing import Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embeddings for diffusion timesteps.

    Attributes:
        dim: Embedding dimension (must be even).
    """

    dim: int

    @nn.compact
    def __call__(self, x):
        """Compute sinusoidal embeddings.

        Args:
            x: Timesteps of shape (batch,) or scalar.

        Returns:
            Embeddings of shape (batch, dim).
        """
        half_dim = self.dim // 2
        emb = jnp.log(10000) / (half_dim - 1)
        emb = jnp.exp(jnp.arange(half_dim) * -emb)

        # Handle both scalar and batch inputs
        x = jnp.atleast_1d(x)
        emb = x[:, None] * emb[None, :]
        emb = jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)
        return emb


class Mish(nn.Module):
    """Mish activation function: x * tanh(softplus(x))."""

    @nn.compact
    def __call__(self, x):
        return x * jnp.tanh(nn.softplus(x))


class Conv1dBlock(nn.Module):
    """Conv1D block with GroupNorm and Mish activation.

    Attributes:
        out_channels: Number of output channels.
        kernel_size: Convolution kernel size.
        n_groups: Number of groups for GroupNorm.
    """

    out_channels: int
    kernel_size: int = 5
    n_groups: int = 8

    @nn.compact
    def __call__(self, x):
        """Apply Conv1D + GroupNorm + Mish.

        Args:
            x: Input of shape (batch, length, channels).

        Returns:
            Output of shape (batch, length, out_channels).
        """
        # Conv1D with 'SAME' padding
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size,),
            padding='SAME',
            kernel_init=default_init(),
        )(x)

        # GroupNorm (operates on last axis by default in Flax)
        x = nn.GroupNorm(num_groups=self.n_groups)(x)

        # Mish activation
        x = x * jnp.tanh(nn.softplus(x))

        return x


class ConditionalResidualBlock1D(nn.Module):
    """Conditional residual block with FiLM conditioning.

    Uses Feature-wise Linear Modulation (FiLM) to condition on embeddings.

    Attributes:
        out_channels: Number of output channels.
        kernel_size: Convolution kernel size.
        n_groups: Number of groups for GroupNorm.
        cond_dim: Conditioning embedding dimension.
        cond_predict_scale: Whether to predict scale (affine) or just bias.
    """

    out_channels: int
    kernel_size: int = 5
    n_groups: int = 8
    cond_dim: int = 256
    cond_predict_scale: bool = True

    @nn.compact
    def __call__(self, x, cond):
        """Apply conditional residual block.

        Args:
            x: Input of shape (batch, length, channels).
            cond: Conditioning embedding of shape (batch, cond_dim).

        Returns:
            Output of shape (batch, length, out_channels).
        """
        in_channels = x.shape[-1]

        # First conv block
        out = Conv1dBlock(
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            n_groups=self.n_groups,
        )(x)

        # FiLM conditioning: predict scale and bias from condition
        if self.cond_predict_scale:
            # Predict both scale and bias
            cond_out = nn.Dense(self.out_channels * 2, kernel_init=default_init())(cond)
            scale, bias = jnp.split(cond_out, 2, axis=-1)
            scale = scale[:, None, :]  # (batch, 1, out_channels)
            bias = bias[:, None, :]
            out = out * (1 + scale) + bias
        else:
            # Predict only bias
            bias = nn.Dense(self.out_channels, kernel_init=default_init())(cond)
            bias = bias[:, None, :]  # (batch, 1, out_channels)
            out = out + bias

        # Second conv block
        out = Conv1dBlock(
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            n_groups=self.n_groups,
        )(out)

        # Residual connection (with projection if channels don't match)
        if in_channels != self.out_channels:
            x = nn.Conv(
                features=self.out_channels,
                kernel_size=(1,),
                kernel_init=default_init(),
            )(x)

        return x + out


class Downsample1d(nn.Module):
    """Downsample by factor of 2 using strided convolution.

    Attributes:
        out_channels: Number of output channels.
    """

    out_channels: int

    @nn.compact
    def __call__(self, x):
        """Downsample input.

        Args:
            x: Input of shape (batch, length, channels).

        Returns:
            Output of shape (batch, length//2, out_channels).
        """
        return nn.Conv(
            features=self.out_channels,
            kernel_size=(3,),
            strides=(2,),
            padding='SAME',
            kernel_init=default_init(),
        )(x)


class Upsample1d(nn.Module):
    """Upsample by factor of 2 using transposed convolution.

    Attributes:
        out_channels: Number of output channels.
    """

    out_channels: int

    @nn.compact
    def __call__(self, x):
        """Upsample input.

        Args:
            x: Input of shape (batch, length, channels).

        Returns:
            Output of shape (batch, length*2, out_channels).
        """
        return nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(4,),
            strides=(2,),
            padding='SAME',
            kernel_init=default_init(),
        )(x)


class ConditionalUnet1D(nn.Module):
    """Conditional 1D U-Net for diffusion policy.

    Architecture follows the Diffusion Policy paper with:
    - Sinusoidal timestep embeddings
    - Global conditioning via FiLM
    - Encoder-decoder with skip connections

    Attributes:
        action_dim: Action dimension (output channels).
        down_dims: Channel dimensions for each encoder level.
        kernel_size: Convolution kernel size.
        n_groups: Number of groups for GroupNorm.
        cond_predict_scale: Whether to use scale in FiLM conditioning.
        diffusion_step_embed_dim: Dimension for timestep embeddings.
    """

    action_dim: int
    down_dims: Tuple[int, ...] = (256, 512, 1024)
    kernel_size: int = 5
    n_groups: int = 8
    cond_predict_scale: bool = True
    diffusion_step_embed_dim: int = 256

    @nn.compact
    def __call__(self, x, timesteps, global_cond=None):
        """Forward pass of the U-Net.

        Args:
            x: Noisy action sequences of shape (batch, horizon, action_dim).
            timesteps: Diffusion timesteps of shape (batch,) or scalar.
            global_cond: Optional global conditioning of shape (batch, cond_dim).

        Returns:
            Predicted noise of shape (batch, horizon, action_dim).
        """
        # Compute timestep embeddings
        timesteps = jnp.atleast_1d(timesteps)
        t_emb = SinusoidalPosEmb(self.diffusion_step_embed_dim)(timesteps)
        t_emb = nn.Dense(self.diffusion_step_embed_dim * 4, kernel_init=default_init())(t_emb)
        t_emb = t_emb * jnp.tanh(nn.softplus(t_emb))  # Mish
        t_emb = nn.Dense(self.diffusion_step_embed_dim, kernel_init=default_init())(t_emb)

        # Concatenate with global conditioning if provided
        if global_cond is not None:
            cond = jnp.concatenate([t_emb, global_cond], axis=-1)
        else:
            cond = t_emb
        cond_dim = cond.shape[-1]

        # Initial projection
        x = nn.Conv(
            features=self.down_dims[0],
            kernel_size=(1,),
            kernel_init=default_init(),
        )(x)

        # Encoder path
        skip_connections = []
        for i, dim in enumerate(self.down_dims):
            # Two residual blocks per level
            x = ConditionalResidualBlock1D(
                out_channels=dim,
                kernel_size=self.kernel_size,
                n_groups=self.n_groups,
                cond_dim=cond_dim,
                cond_predict_scale=self.cond_predict_scale,
            )(x, cond)

            x = ConditionalResidualBlock1D(
                out_channels=dim,
                kernel_size=self.kernel_size,
                n_groups=self.n_groups,
                cond_dim=cond_dim,
                cond_predict_scale=self.cond_predict_scale,
            )(x, cond)

            skip_connections.append(x)

            # Downsample (except at the last level)
            if i < len(self.down_dims) - 1:
                x = Downsample1d(self.down_dims[i + 1])(x)

        # Middle blocks
        x = ConditionalResidualBlock1D(
            out_channels=self.down_dims[-1],
            kernel_size=self.kernel_size,
            n_groups=self.n_groups,
            cond_dim=cond_dim,
            cond_predict_scale=self.cond_predict_scale,
        )(x, cond)

        x = ConditionalResidualBlock1D(
            out_channels=self.down_dims[-1],
            kernel_size=self.kernel_size,
            n_groups=self.n_groups,
            cond_dim=cond_dim,
            cond_predict_scale=self.cond_predict_scale,
        )(x, cond)

        # Decoder path
        for i, dim in enumerate(reversed(self.down_dims)):
            # Get skip connection
            skip = skip_connections.pop()

            # Concatenate skip connection along channel dimension
            x = jnp.concatenate([x, skip], axis=-1)

            # Two residual blocks per level
            x = ConditionalResidualBlock1D(
                out_channels=dim,
                kernel_size=self.kernel_size,
                n_groups=self.n_groups,
                cond_dim=cond_dim,
                cond_predict_scale=self.cond_predict_scale,
            )(x, cond)

            x = ConditionalResidualBlock1D(
                out_channels=dim,
                kernel_size=self.kernel_size,
                n_groups=self.n_groups,
                cond_dim=cond_dim,
                cond_predict_scale=self.cond_predict_scale,
            )(x, cond)

            # Upsample (except at the last level)
            if i < len(self.down_dims) - 1:
                next_dim = list(reversed(self.down_dims))[i + 1]
                x = Upsample1d(next_dim)(x)

        # Final projection to action dimension
        x = nn.Conv(
            features=self.action_dim,
            kernel_size=(1,),
            kernel_init=default_init(0.01),  # Small init for final layer
        )(x)

        return x
