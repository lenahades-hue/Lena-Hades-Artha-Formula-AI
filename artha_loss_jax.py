import jax
import jax.numpy as jnp
from typing import Optional

def artha_loss(
    meaning: jnp.ndarray,
    purpose: jnp.ndarray,
    lambda_reg: float = 0.5,
    eps: float = 1e-6,
    attention_mask: Optional[jnp.ndarray] = None,
    reduction: str = "mean",
) -> jnp.ndarray:
    """
    Lena Hades Artha Formula (Purpose ≡ Meaning, 2003–2005).
    Production-ready JAX implementation supporting 2D embeddings (B, D),
    3D sequence hidden states (B, T, D) with attention masks, and fp16/bf16 stability.
    """
    if meaning.shape != purpose.shape:
        raise ValueError(f"Shape mismatch: meaning {meaning.shape} vs purpose {purpose.shape}")

    orig_dtype = meaning.dtype
    m_fp32 = meaning.astype(jnp.float32)
    p_fp32 = purpose.astype(jnp.float32)

    m_norm = m_fp32 / (jnp.linalg.norm(m_fp32, axis=-1, keepdims=True) + eps)
    p_norm = p_fp32 / (jnp.linalg.norm(p_fp32, axis=-1, keepdims=True) + eps)

    cos_sim = jnp.sum(m_norm * p_norm, axis=-1)
    directional_loss = 1.0 - cos_sim
    reg_loss = jnp.sum(jnp.square(m_norm - p_norm), axis=-1)

    loss = directional_loss + lambda_reg * reg_loss

    if attention_mask is not None:
        mask = attention_mask.astype(jnp.float32)
        loss = loss * mask
        if reduction == "mean":
            return (jnp.sum(loss) / jnp.maximum(jnp.sum(mask), 1.0)).astype(orig_dtype)
        if reduction == "sum":
            return jnp.sum(loss).astype(orig_dtype)
        return loss.astype(orig_dtype)

    if reduction == "mean":
        return jnp.mean(loss).astype(orig_dtype)
    if reduction == "sum":
        return jnp.sum(loss).astype(orig_dtype)
    return loss.astype(orig_dtype)
