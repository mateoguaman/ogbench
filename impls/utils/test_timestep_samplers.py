"""Test and visualize different timestep sampling strategies for flow matching.

This script demonstrates the 5 timestep sampling strategies:
1. Uniform
2. Logit-Normal
3. Mode
4. CosMap
5. Beta

Run this script to generate histograms showing the distribution of sampled timesteps.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from flow_matching_utils import FlowMatchingSchedule


def test_sampler(sampler_name, sampler_kwargs=None, num_samples=10000):
    """Test a specific timestep sampler and return samples.

    Args:
        sampler_name: Name of the sampler ('uniform', 'logit_normal', 'mode', 'cosmap', 'beta')
        sampler_kwargs: Additional kwargs for the sampler
        num_samples: Number of samples to generate

    Returns:
        Array of sampled timesteps
    """
    if sampler_kwargs is None:
        sampler_kwargs = {}

    # Create schedule with specified sampler
    schedule = FlowMatchingSchedule.create(
        num_timesteps=100,
        timestep_sampler=sampler_name,
        **sampler_kwargs
    )

    # Sample timesteps
    rng = jax.random.PRNGKey(0)
    samples = schedule.sample_timesteps(rng, num_samples)

    return samples


def visualize_samplers():
    """Visualize all 5 timestep sampling strategies."""

    samplers = [
        ('uniform', {}, 'Uniform'),
        ('logit_normal', {'logit_normal_loc': 0.0, 'logit_normal_scale': 1.0}, 'Logit-Normal (loc=0, scale=1)'),
        ('logit_normal', {'logit_normal_loc': 0.0, 'logit_normal_scale': 2.0}, 'Logit-Normal (loc=0, scale=2)'),
        ('mode', {'mode_scale': 0.5}, 'Mode (scale=0.5, favors middle)'),
        ('mode', {'mode_scale': 2.0}, 'Mode (scale=2.0, favors endpoints)'),
        ('cosmap', {}, 'CosMap'),
        ('beta', {'beta_alpha': 1.5, 'beta_beta': 1.0, 'beta_s': 0.999}, 'Beta (α=1.5, β=1.0, s=0.999, default, early emphasis)'),
        ('beta', {'beta_alpha': 1.0, 'beta_beta': 1.0, 'beta_s': 0.999}, 'Beta (α=1, β=1, uniform on [0,s])'),
        ('beta', {'beta_alpha': 3.0, 'beta_beta': 1.0, 'beta_s': 0.999}, 'Beta (α=3, β=1, stronger early emphasis)'),
        ('beta', {'beta_alpha': 1.0, 'beta_beta': 3.0, 'beta_s': 0.999}, 'Beta (α=1, β=3, late/data emphasis)'),
    ]

    fig, axes = plt.subplots(5, 2, figsize=(14, 16))
    axes = axes.flatten()

    for idx, (sampler_name, sampler_kwargs, title) in enumerate(samplers):
        samples = test_sampler(sampler_name, sampler_kwargs, num_samples=10000)

        ax = axes[idx]
        ax.hist(samples, bins=50, density=True, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Timestep τ')
        ax.set_ylabel('Density')
        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3)

        # Add statistics
        mean_val = jnp.mean(samples)
        std_val = jnp.std(samples)
        ax.text(0.02, 0.98, f'μ={mean_val:.3f}\nσ={std_val:.3f}',
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig('timestep_sampling_strategies.png', dpi=150)
    print("Saved visualization to timestep_sampling_strategies.png")
    plt.close()


def compare_all_samplers():
    """Print statistics for all samplers."""

    print("=" * 80)
    print("TIMESTEP SAMPLING STRATEGIES COMPARISON")
    print("=" * 80)

    samplers = [
        ('uniform', {}, 'Uniform'),
        ('logit_normal', {'logit_normal_loc': 0.0, 'logit_normal_scale': 1.0}, 'Logit-Normal'),
        ('mode', {'mode_scale': 1.0}, 'Mode'),
        ('cosmap', {}, 'CosMap'),
        ('beta', {'beta_alpha': 1.5, 'beta_beta': 1.0, 'beta_s': 0.999}, 'Beta'),
    ]

    for sampler_name, sampler_kwargs, title in samplers:
        samples = test_sampler(sampler_name, sampler_kwargs, num_samples=100000)

        mean_val = jnp.mean(samples)
        std_val = jnp.std(samples)
        median_val = jnp.median(samples)
        min_val = jnp.min(samples)
        max_val = jnp.max(samples)

        print(f"\n{title}:")
        print(f"  Sampler: {sampler_name}")
        print(f"  Parameters: {sampler_kwargs}")
        print(f"  Mean:   {mean_val:.4f}")
        print(f"  Std:    {std_val:.4f}")
        print(f"  Median: {median_val:.4f}")
        print(f"  Min:    {min_val:.4f}")
        print(f"  Max:    {max_val:.4f}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    print("Testing timestep sampling strategies...\n")

    # Print statistics
    compare_all_samplers()

    # Generate visualizations
    print("\nGenerating visualizations...")
    visualize_samplers()

    print("\nDone!")
