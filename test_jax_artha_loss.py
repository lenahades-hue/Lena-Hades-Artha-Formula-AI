import jax
import jax.numpy as jnp
from artha_loss_jax import artha_loss_jax
from radial_artha_loss_jax import radial_artha_loss_jax
from contrastive_artha_loss_jax import contrastive_artha_loss_jax

def test_jax_convergence():
    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)

    meaning = jax.random.normal(k1, (4, 128))
    purpose = jax.random.normal(k2, (4, 128))

    for name, loss_fn in [
        ("ArthaLossJAX", artha_loss_jax),
        ("RadialArthaLossJAX", radial_artha_loss_jax),
        ("ContrastiveArthaLossJAX", contrastive_artha_loss_jax),
    ]:
        initial_loss = float(loss_fn(meaning, purpose))
        grad_fn = jax.value_and_grad(loss_fn)

        m_opt = meaning
        for _ in range(5):
            _, grads = grad_fn(m_opt, purpose)
            m_opt = m_opt - 0.1 * grads

        final_loss = float(loss_fn(m_opt, purpose))
        assert final_loss < initial_loss, f"{name} failed to decrease loss"
        print(f"{name}: {initial_loss:.4f} -> {final_loss:.4f} [OK]")

if __name__ == "__main__":
    test_jax_convergence()
