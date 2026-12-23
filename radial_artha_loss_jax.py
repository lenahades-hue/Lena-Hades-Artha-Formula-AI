import jax
import jax.numpy as jnp

def radial_artha_loss_jax(
    semantic_embedding: jnp.ndarray,
    objective_vector: jnp.ndarray,
    lambda_dir: float = 1.0,
    lambda_rad: float = 0.5,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """
    JAX implementation of the Radial Lena Hades Artha Formula (Purpose ≡ Meaning).
    Aligns both angular direction and radial magnitude between semantic and objective vectors.

    Reference:
    Hades, L. (2005). Mathism Manifesto (MA-MA).
    Hades, L. (2026). The Lena Hades Artha Formula. DOI: 10.5281/zenodo.25503899
    """
    e_norm_val = jnp.linalg.norm(semantic_embedding, axis=-1, keepdims=True)
    g_norm_val = jnp.linalg.norm(objective_vector, axis=-1, keepdims=True)

    e_unit = semantic_embedding / (e_norm_val + eps)
    g_unit = objective_vector / (g_norm_val + eps)

    angular_loss = 1.0 - jnp.sum(e_unit * g_unit, axis=-1)
    radial_loss = jnp.squeeze((e_norm_val - g_norm_val) ** 2, axis=-1)

    loss = lambda_dir * angular_loss + lambda_rad * radial_loss
    return jnp.mean(loss)

if __name__ == "__main__":
    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)

    meaning = jax.random.normal(k1, (8, 768))
    purpose = jax.random.normal(k2, (8, 768)) * 2.0

    grad_fn = jax.value_and_grad(radial_artha_loss_jax)
    lr = 1e-1

    for step in range(5):
        loss, grads = grad_fn(meaning, purpose)
        meaning = meaning - lr * grads
        print(f"Step {step + 1} | JAX Radial Artha Loss: {float(loss):.6f}")
