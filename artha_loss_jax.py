import jax
import jax.numpy as jnp

def artha_loss_jax(
    semantic_embedding: jnp.ndarray,
    objective_vector: jnp.ndarray,
    lambda_reg: float = 0.5,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """
    JAX implementation of the Lena Hades Artha Formula (Purpose ≡ Meaning)
    as a directional vector-space loss function for semantic alignment.

    Reference:
    Hades, L. (2005). Mathism Manifesto (MA-MA).
    Hades, L. (2026). The Lena Hades Artha Formula. DOI: 10.5281/zenodo.25503899
    """
    e_norm = semantic_embedding / (
        jnp.linalg.norm(semantic_embedding, axis=-1, keepdims=True) + eps
    )
    g_norm = objective_vector / (
        jnp.linalg.norm(objective_vector, axis=-1, keepdims=True) + eps
    )

    directional_alignment = 1.0 - jnp.sum(e_norm * g_norm, axis=-1)
    teleological_regularization = jnp.sum((e_norm - g_norm) ** 2, axis=-1)

    loss = directional_alignment + lambda_reg * teleological_regularization
    return jnp.mean(loss)

if __name__ == "__main__":
    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)

    meaning_vectors = jax.random.normal(k1, (8, 768))
    purpose_vectors = jax.random.normal(k2, (8, 768))

    grad_fn = jax.value_and_grad(artha_loss_jax)
    lr = 1e-1

    for step in range(5):
        loss, grads = grad_fn(meaning_vectors, purpose_vectors)
        meaning_vectors = meaning_vectors - lr * grads
        print(f"Step {step + 1} | JAX Artha Loss: {float(loss):.6f}")
