import jax
import jax.numpy as jnp

def contrastive_artha_loss_jax(
    semantic_embedding: jnp.ndarray,
    objective_vector: jnp.ndarray,
    temperature: float = 0.07,
    lambda_reg: float = 0.5,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """
    JAX implementation of Contrastive Lena Hades Artha Loss (Purpose ≡ Meaning).
    Aligns semantic embeddings with their true objective vectors while repelling
    mismatched targets in the batch, regularized on the unit hypersphere.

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

    logits = jnp.matmul(e_norm, g_norm.T) / temperature
    batch_size = semantic_embedding.shape[0]
    labels = jnp.arange(batch_size)

    log_probs = jax.nn.log_softmax(logits, axis=-1)
    contrastive_loss = -jnp.mean(log_probs[jnp.arange(batch_size), labels])

    teleological_reg = jnp.mean(jnp.sum((e_norm - g_norm) ** 2, axis=-1))

    return contrastive_loss + lambda_reg * teleological_reg

if __name__ == "__main__":
    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)

    meaning = jax.random.normal(k1, (8, 768))
    purpose = jax.random.normal(k2, (8, 768))

    grad_fn = jax.value_and_grad(contrastive_artha_loss_jax)
    lr = 1e-1

    for step in range(5):
        loss, grads = grad_fn(meaning, purpose)
        meaning = meaning - lr * grads
        print(f"Step {step + 1} | JAX Contrastive Artha Loss: {float(loss):.6f}")
