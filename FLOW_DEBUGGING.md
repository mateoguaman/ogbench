# Flow Matching Model Bottoming Out - Debugging Guide

## Problem Description

- **Training loss and validation loss bottom out**
- **Validation target std**: ~1.4
- **Validation predicted std**: ~1.1 (lower than target)

This indicates the model is **underfitting** - it's not learning the full variance of the velocity field.

## Critical Issues Found

### 🔴 Issue 1: Inference Starting from Zeros (CRITICAL BUG)

**Location**: `impls/agents/flow_gcbc.py:232`

```python
# WRONG: Starting from zeros instead of noise!
if seed is not None:
    x = jax.random.normal(seed, (batch_size, horizon, action_dim))
else:
    print("No seed provided for sampling")
    x = jnp.zeros((batch_size, horizon, action_dim))  # ❌ BUG!
```

**Problem**: During evaluation (when `seed=None`), the model starts from **zeros** instead of noise. This breaks the flow matching assumption that we integrate from noise (τ=0) to data (τ=1).

**Impact**:
- Model doesn't actually sample from the noise distribution
- Can cause mode collapse to predicting the mean
- Explains low predicted std (1.1 vs 1.4 target)

**Fix**:
```python
# Start from noise (τ=0)
if seed is not None:
    x = jax.random.normal(seed, (batch_size, horizon, action_dim))
else:
    # FIXED: Use self.rng to generate noise
    rng, noise_rng = jax.random.split(self.rng)
    x = jax.random.normal(noise_rng, (batch_size, horizon, action_dim))
```

### 🟡 Issue 2: High EMA Decay

**Location**: `impls/agents/flow_gcbc.py:419`

```python
ema_decay=0.75,  # Too high!
```

**Problem**: EMA decay of 0.75 creates a heavily smoothed target network. This means:
- Target network updates very slowly
- Predicted actions are over-smoothed (explains lower std)
- Training might be too conservative

**Recommended values**:
- **For stable training**: 0.95 - 0.99
- **For faster adaptation**: 0.999 - 0.9999 (as used in Diffusion Policy paper)

**Fix**:
```python
ema_decay=0.995,  # Much better!
```

### 🟡 Issue 3: Low Number of Inference Steps

**Location**: `impls/agents/flow_gcbc.py:428`

```python
num_inference_steps=10,  # Too low for accurate integration
```

**Problem**: Only 10 Euler integration steps might not be enough for accurate ODE solving. The pi0 paper typically uses more steps.

**Recommended values**:
- **Minimum**: 20 steps
- **Good**: 50 steps
- **Best quality**: 100+ steps

**Fix**:
```python
num_inference_steps=50,  # Better accuracy
```

### 🟢 Issue 4: Beta Timestep Sampler Settings

**Location**: `impls/agents/flow_gcbc.py:438-440`

```python
beta_alpha=1.5,   # Emphasizes early timesteps
beta_beta=1.0,
beta_s=0.999,
```

**Analysis**: Beta(1.5, 1.0) with transformation τ = s(1-v) creates a distribution that:
- Mean τ ≈ 0.40 (emphasizes early/intermediate timesteps)
- Doesn't sample τ close to 1.0 enough
- Might not learn the data region well

**Alternative samplers to try**:

1. **Uniform** (baseline):
```python
timestep_sampler='uniform',
```

2. **Logit-normal** (emphasizes middle):
```python
timestep_sampler='logit_normal',
logit_normal_loc=0.0,
logit_normal_scale=1.0,
```

3. **Beta with balanced params**:
```python
beta_alpha=2.0,
beta_beta=2.0,  # More balanced
beta_s=0.999,
```

## Additional Potential Issues

### 5. Network Capacity

**DiT configuration**:
```python
dit_hidden_size=256,    # Might be too small
dit_depth=12,           # Good
dit_num_heads=16,       # Good
```

**Recommendations**:
- Try increasing `dit_hidden_size` to 384 or 512
- The original Diffusion Policy uses hidden_size=384

### 6. Action Normalization

**Check**: Are actions properly normalized?
- Normalized actions should have mean ≈ 0, std ≈ 1
- Over-normalization can reduce variance

**Debug**: Add logging to check:
```python
print(f"Action mean: {jnp.mean(actions_norm):.3f}")
print(f"Action std: {jnp.std(actions_norm):.3f}")
```

### 7. Velocity Target Scaling

**Current**: `velocity_target = x_1 - ε`

With normalized actions where x_1 ∈ [-1, 1] and ε ~ N(0, 1):
- Velocity targets can be large (magnitude ~2-3)
- Network might struggle to predict large velocities

**Potential fix**: Add velocity scaling
```python
# Scale velocity targets to have unit variance
velocity_scale = jnp.std(velocity_target)
velocity_target = velocity_target / (velocity_scale + 1e-6)

# During inference, scale back
velocity_pred = velocity_pred * velocity_scale
```

## Recommended Fixes (Priority Order)

### 1. Fix inference initialization (CRITICAL)

```python
# In sample_actions method
if seed is not None:
    x = jax.random.normal(seed, (batch_size, horizon, action_dim))
else:
    # Use agent's RNG instead of zeros
    rng, noise_rng = jax.random.split(self.rng)
    x = jax.random.normal(noise_rng, (batch_size, horizon, action_dim))
```

### 2. Increase EMA decay

```python
ema_decay=0.995,  # From 0.75
```

### 3. Increase inference steps

```python
num_inference_steps=50,  # From 10
```

### 4. Try uniform timestep sampling first

```python
timestep_sampler='uniform',  # From 'beta'
```

### 5. Increase network size

```python
dit_hidden_size=384,  # From 256
```

## Testing Protocol

1. **Apply Fix #1 (inference init)** - This alone might solve the issue
2. **Check**: Val predicted std should increase toward 1.4
3. **Apply Fix #2 (EMA decay)** - Should see less smoothing
4. **Check**: Training should be less conservative
5. **Apply Fix #3 (inference steps)** - Better integration accuracy
6. **Check**: Actions should be smoother
7. **If still bottoming out**: Try fixes #4-5

## Diagnostic Logging

Add this to your training loop to monitor:

```python
# In flow_loss method, add to info dict:
info.update({
    'velocity_target_norm': jnp.linalg.norm(velocity_target, axis=(1,2)).mean(),
    'velocity_pred_norm': jnp.linalg.norm(predicted_velocity, axis=(1,2)).mean(),
    'x_tau_norm': jnp.linalg.norm(x_tau, axis=(1,2)).mean(),
    'tau_min': jnp.min(tau),
    'tau_max': jnp.max(tau),
})
```

Watch for:
- Velocity magnitudes should be similar (target vs pred)
- τ should cover full range [0, 1]
- x_τ norm should decrease as τ increases

## Expected Results After Fixes

- ✅ Val predicted std increases to ~1.3-1.4 (matching target)
- ✅ Training loss continues to decrease
- ✅ Actions have proper variance
- ✅ Evaluation performance improves

## Pi0 Paper Settings (Reference)

For comparison, the π0 paper uses:
- Timestep sampling: Logit-normal (default) or Time-Uniform
- Integration steps: 50-100 for high quality
- Network: DiT with hidden_size=384-512
- EMA: Not explicitly mentioned, but typically 0.999+

## Quick Test Command

After applying fixes:
```bash
python impls/main.py \
  --agent=impls/agents/flow_gcbc.py \
  --env_name=antmaze-large-navigate-v0 \
  --train_steps=100000 \
  --eval_interval=10000 \
  --seed=0
```

Monitor WandB logs for:
- `flow/velocity_pred_std` should increase
- `flow/flow_loss` should continue decreasing
- `evaluation/overall_success` should improve
