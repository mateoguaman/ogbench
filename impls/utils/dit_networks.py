"""Diffusion Transformer (DiT) architecture for flow matching and diffusion models.

This module implements the DiT architecture from "Scalable Diffusion Models with Transformers"
(Peebles & Xie, 2023, https://arxiv.org/abs/2212.09748).

Key features:
- Transformer-based architecture replacing U-Net
- Adaptive Layer Normalization (adaLN) for timestep conditioning
- Patch-based processing for sequences
- Multiple conditioning mechanisms (adaLN, adaLN-Zero, cross-attention)
"""

from typing import Sequence, Optional, Callable
import flax.linen as nn
import jax
import jax.numpy as jnp


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def modulate(x, shift, scale):
    """Apply affine transformation: scale * x + shift."""
    return x * (1 + scale) + shift


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embeddings for timesteps.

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

        x = jnp.atleast_1d(x)
        emb = x[:, None] * emb[None, :]
        emb = jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)
        return emb


class TimestepEmbedder(nn.Module):
    """Embeds timesteps into a latent space.

    Attributes:
        hidden_size: Size of hidden layer.
        frequency_embedding_size: Size of frequency embeddings.
    """

    hidden_size: int
    frequency_embedding_size: int = 256

    @nn.compact
    def __call__(self, t):
        """Embed timesteps.

        Args:
            t: Timesteps of shape (batch,) or scalar.

        Returns:
            Embeddings of shape (batch, hidden_size).
        """
        t_freq = SinusoidalPosEmb(self.frequency_embedding_size)(t)
        t_emb = nn.Dense(self.hidden_size, kernel_init=default_init())(t_freq)
        t_emb = nn.silu(t_emb)
        t_emb = nn.Dense(self.hidden_size, kernel_init=default_init())(t_emb)
        return t_emb


class LabelEmbedder(nn.Module):
    """Embeds class labels or conditioning vectors.

    Attributes:
        num_classes: Number of classes (0 for continuous conditioning).
        hidden_size: Embedding dimension.
        dropout_prob: Dropout probability for classifier-free guidance.
    """

    num_classes: int
    hidden_size: int
    dropout_prob: float = 0.0

    @nn.compact
    def __call__(self, labels, train: bool = False):
        """Embed labels or conditioning.

        Args:
            labels: Class indices (batch,) or continuous features (batch, feat_dim).
            train: Whether in training mode (for dropout).

        Returns:
            Embeddings of shape (batch, hidden_size).
        """
        if self.num_classes > 0:
            # Discrete class labels
            embeddings = nn.Embed(
                num_embeddings=self.num_classes,
                features=self.hidden_size,
                embedding_init=default_init()
            )(labels)
        else:
            # Continuous conditioning
            embeddings = nn.Dense(self.hidden_size, kernel_init=default_init())(labels)
            embeddings = nn.silu(embeddings)
            embeddings = nn.Dense(self.hidden_size, kernel_init=default_init())(embeddings)

        if train and self.dropout_prob > 0:
            embeddings = nn.Dropout(rate=self.dropout_prob, deterministic=False)(embeddings)

        return embeddings


class PatchEmbed(nn.Module):
    """Embed 1D sequences into patches.

    For action sequences (batch, horizon, action_dim), creates patches along the horizon.

    Attributes:
        patch_size: Size of each patch (number of timesteps).
        hidden_size: Dimension of patch embeddings.
        bias: Whether to use bias in projection.
    """

    patch_size: int
    hidden_size: int
    bias: bool = True

    @nn.compact
    def __call__(self, x):
        """Embed sequence into patches.

        Args:
            x: Input of shape (batch, horizon, action_dim).

        Returns:
            Patch embeddings of shape (batch, num_patches, hidden_size).
        """
        batch_size, horizon, action_dim = x.shape

        # Ensure horizon is divisible by patch_size
        assert horizon % self.patch_size == 0, \
            f"Horizon {horizon} must be divisible by patch_size {self.patch_size}"

        num_patches = horizon // self.patch_size

        # Reshape to (batch, num_patches, patch_size * action_dim)
        x = x.reshape(batch_size, num_patches, self.patch_size * action_dim)

        # Linear projection to hidden_size
        x = nn.Dense(self.hidden_size, use_bias=self.bias, kernel_init=default_init())(x)

        return x


class Attention(nn.Module):
    """Multi-head self-attention.

    Attributes:
        dim: Input dimension.
        num_heads: Number of attention heads.
        qkv_bias: Whether to use bias in qkv projection.
    """

    dim: int
    num_heads: int = 8
    qkv_bias: bool = False

    @nn.compact
    def __call__(self, x):
        """Apply multi-head self-attention.

        Args:
            x: Input of shape (batch, seq_len, dim).

        Returns:
            Output of shape (batch, seq_len, dim).
        """
        batch_size, seq_len, dim = x.shape
        head_dim = dim // self.num_heads
        assert dim % self.num_heads == 0, "dim must be divisible by num_heads"

        # Project to q, k, v
        qkv = nn.Dense(dim * 3, use_bias=self.qkv_bias, kernel_init=default_init())(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, head_dim)
        qkv = jnp.transpose(qkv, (2, 0, 3, 1, 4))  # (3, batch, num_heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention
        scale = head_dim ** -0.5
        attn = (q @ jnp.swapaxes(k, -2, -1)) * scale
        attn = jax.nn.softmax(attn, axis=-1)

        # Combine heads
        x = attn @ v  # (batch, num_heads, seq_len, head_dim)
        x = jnp.transpose(x, (0, 2, 1, 3))  # (batch, seq_len, num_heads, head_dim)
        x = x.reshape(batch_size, seq_len, dim)

        # Output projection
        x = nn.Dense(dim, kernel_init=default_init())(x)

        return x


class MLP(nn.Module):
    """MLP block with GELU activation.

    Attributes:
        hidden_size: Input/output dimension.
        mlp_ratio: Ratio of hidden dimension to input dimension.
    """

    hidden_size: int
    mlp_ratio: float = 4.0

    @nn.compact
    def __call__(self, x):
        """Apply MLP.

        Args:
            x: Input of shape (batch, seq_len, hidden_size).

        Returns:
            Output of shape (batch, seq_len, hidden_size).
        """
        hidden_dim = int(self.hidden_size * self.mlp_ratio)
        x = nn.Dense(hidden_dim, kernel_init=default_init())(x)
        x = nn.gelu(x, approximate=False)
        x = nn.Dense(self.hidden_size, kernel_init=default_init())(x)
        return x


class DiTBlock(nn.Module):
    """DiT transformer block with adaptive layer norm.

    Implements the adaLN-Zero variant from the paper, which:
    1. Applies LayerNorm with adaptive scale/shift from conditioning
    2. Self-attention
    3. Another LayerNorm with adaptive scale/shift
    4. MLP
    5. Gates the residual connections with learned parameters

    Attributes:
        hidden_size: Dimension of the block.
        num_heads: Number of attention heads.
        mlp_ratio: MLP hidden dimension ratio.
    """

    hidden_size: int
    num_heads: int = 8
    mlp_ratio: float = 4.0

    @nn.compact
    def __call__(self, x, c):
        """Apply DiT block.

        Args:
            x: Input of shape (batch, seq_len, hidden_size).
            c: Conditioning of shape (batch, hidden_size).

        Returns:
            Output of shape (batch, seq_len, hidden_size).
        """
        # adaLN modulation parameters
        # 6 parameters: scale/shift for attn, scale/shift for mlp, gate for attn, gate for mlp
        adaLN_params = nn.Dense(6 * self.hidden_size, kernel_init=nn.initializers.zeros)(c)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(
            adaLN_params, 6, axis=-1
        )

        # Add broadcasting dimension for sequence length
        shift_msa = shift_msa[:, None, :]
        scale_msa = scale_msa[:, None, :]
        gate_msa = gate_msa[:, None, :]
        shift_mlp = shift_mlp[:, None, :]
        scale_mlp = scale_mlp[:, None, :]
        gate_mlp = gate_mlp[:, None, :]

        # Self-attention with adaLN
        norm_x = nn.LayerNorm()(x)
        norm_x = modulate(norm_x, shift_msa, scale_msa)
        attn_out = Attention(dim=self.hidden_size, num_heads=self.num_heads)(norm_x)
        x = x + gate_msa * attn_out

        # MLP with adaLN
        norm_x = nn.LayerNorm()(x)
        norm_x = modulate(norm_x, shift_mlp, scale_mlp)
        mlp_out = MLP(hidden_size=self.hidden_size, mlp_ratio=self.mlp_ratio)(norm_x)
        x = x + gate_mlp * mlp_out

        return x


class FinalLayer(nn.Module):
    """Final layer for DiT to output predictions.

    Applies adaptive layer norm followed by linear projection.

    Attributes:
        hidden_size: Input dimension.
        patch_size: Size of each patch.
        out_channels: Number of output channels per timestep.
    """

    hidden_size: int
    patch_size: int
    out_channels: int

    @nn.compact
    def __call__(self, x, c):
        """Apply final layer.

        Args:
            x: Input of shape (batch, num_patches, hidden_size).
            c: Conditioning of shape (batch, hidden_size).

        Returns:
            Output of shape (batch, num_patches, patch_size * out_channels).
        """
        # adaLN modulation
        adaLN_params = nn.Dense(2 * self.hidden_size, kernel_init=nn.initializers.zeros)(c)
        shift, scale = jnp.split(adaLN_params, 2, axis=-1)
        shift = shift[:, None, :]
        scale = scale[:, None, :]

        # Normalize and modulate
        x = nn.LayerNorm()(x)
        x = modulate(x, shift, scale)

        # Project to output
        x = nn.Dense(self.patch_size * self.out_channels, kernel_init=nn.initializers.zeros)(x)

        return x


class DiT1D(nn.Module):
    """Diffusion Transformer for 1D sequences (actions).

    Architecture:
    1. Patchify input sequences
    2. Add positional embeddings
    3. Process with transformer blocks
    4. Unpatchify to output space

    Attributes:
        action_dim: Action dimension (output channels per timestep).
        hidden_size: Dimension of transformer.
        depth: Number of transformer blocks.
        num_heads: Number of attention heads.
        mlp_ratio: MLP hidden dimension ratio.
        patch_size: Size of each patch (number of timesteps).
        learn_sigma: Whether to predict variance (not typically used in flow matching).
        num_classes: Number of conditioning classes (0 for continuous).
        class_dropout_prob: Dropout for classifier-free guidance.
    """

    action_dim: int
    hidden_size: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    patch_size: int = 4
    learn_sigma: bool = False
    num_classes: int = 0
    class_dropout_prob: float = 0.0

    @nn.compact
    def __call__(self, x, timesteps, global_cond=None, train: bool = False):
        """Forward pass of DiT.

        Args:
            x: Noisy action sequences of shape (batch, horizon, action_dim).
            timesteps: Timesteps of shape (batch,) or scalar.
            global_cond: Optional global conditioning of shape (batch, cond_dim).
            train: Whether in training mode.

        Returns:
            Predicted noise/velocity of shape (batch, horizon, action_dim).
        """
        batch_size, horizon, action_dim = x.shape

        # Patchify
        x = PatchEmbed(
            patch_size=self.patch_size,
            hidden_size=self.hidden_size
        )(x)  # (batch, num_patches, hidden_size)

        num_patches = x.shape[1]

        # Add positional embeddings
        pos_embed = self.param(
            'pos_embed',
            nn.initializers.normal(stddev=0.02),
            (1, num_patches, self.hidden_size)
        )
        x = x + pos_embed

        # Timestep embedding
        t_emb = TimestepEmbedder(
            hidden_size=self.hidden_size,
            frequency_embedding_size=256
        )(timesteps)  # (batch, hidden_size)

        # Conditioning embedding
        if global_cond is not None:
            # Use continuous conditioning
            c_emb = LabelEmbedder(
                num_classes=0,  # Continuous
                hidden_size=self.hidden_size,
                dropout_prob=self.class_dropout_prob
            )(global_cond, train=train)

            # Combine timestep and class conditioning
            c = t_emb + c_emb
        else:
            c = t_emb

        # Transformer blocks
        for _ in range(self.depth):
            x = DiTBlock(
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio
            )(x, c)

        # Final layer
        out_channels = 2 * self.action_dim if self.learn_sigma else self.action_dim
        x = FinalLayer(
            hidden_size=self.hidden_size,
            patch_size=self.patch_size,
            out_channels=out_channels
        )(x, c)  # (batch, num_patches, patch_size * out_channels)

        # Unpatchify
        x = x.reshape(batch_size, num_patches * self.patch_size, out_channels)

        # Extract noise/velocity prediction
        if self.learn_sigma:
            x, _ = jnp.split(x, 2, axis=-1)

        return x


# Predefined model configurations from the paper
def DiT_XL_4(**kwargs):
    """DiT-XL/4 model (extra large with patch size 4)."""
    return DiT1D(hidden_size=1152, depth=28, num_heads=16, patch_size=4, **kwargs)


def DiT_L_4(**kwargs):
    """DiT-L/4 model (large with patch size 4)."""
    return DiT1D(hidden_size=1024, depth=24, num_heads=16, patch_size=4, **kwargs)


def DiT_B_4(**kwargs):
    """DiT-B/4 model (base with patch size 4)."""
    return DiT1D(hidden_size=768, depth=12, num_heads=12, patch_size=4, **kwargs)


def DiT_S_4(**kwargs):
    """DiT-S/4 model (small with patch size 4)."""
    return DiT1D(hidden_size=384, depth=12, num_heads=6, patch_size=4, **kwargs)


def DiT_XL_2(**kwargs):
    """DiT-XL/2 model (extra large with patch size 2)."""
    return DiT1D(hidden_size=1152, depth=28, num_heads=16, patch_size=2, **kwargs)


def DiT_L_2(**kwargs):
    """DiT-L/2 model (large with patch size 2)."""
    return DiT1D(hidden_size=1024, depth=24, num_heads=16, patch_size=2, **kwargs)


def DiT_B_2(**kwargs):
    """DiT-B/2 model (base with patch size 2)."""
    return DiT1D(hidden_size=768, depth=12, num_heads=12, patch_size=2, **kwargs)


def DiT_S_2(**kwargs):
    """DiT-S/2 model (small with patch size 2)."""
    return DiT1D(hidden_size=384, depth=12, num_heads=6, patch_size=2, **kwargs)
