# Benchmark & Representation Geometry Analysis (`v2.0.0`)

Reproducible comparison between standard `nn.CosineEmbeddingLoss` and `ArthaLoss` (`v2.0.0`) on noisy semantic cluster alignment (`dim = 128`, 32 target intents, `bfloat16` precision). To reproduce locally, run `python benchmark.py`.

## 1. Quantitative Results (`benchmark.py`)

| Loss Function | Cosine Alignment (↑) | Effective Rank (↑, max 128) | `fp16` / `bf16` NaN Steps (↓) | Native 3D Sequence & Mask Support |
| :--- | :---: | :---: | :---: | :---: |
| `nn.CosineEmbeddingLoss` | `0.3503` | `57.88` | Risk on small-norm `fp16` | No (2D only) |
| **`ArthaLoss v2.0.0` (λ = 0.5)** | **`0.3505`** | **`57.87`** | **`0` (internal `float32` norms)** | **Yes (`(B, T, D)` + `attention_mask`)** |

## 2. Mathematical & Engineering Takeaways

1. **Hypersphere Gradient Consistency:** On the unit hypersphere, squared Euclidean distance satisfies $\|\hat{x} - \hat{y}\|_2^2 = 2(1 - \hat{x} \cdot \hat{y})$. Consequently, in pure pairwise alignment, `ArthaLoss` preserves the exact directional gradient geometry and high effective rank (`57.87` vs. `57.88`, confirming zero dimensional collapse) while scaling gradient magnitude smoothly via $\lambda$.
2. **Mixed-Precision Stability (`fp16` / `bf16`):** Standard cosine implementations can underflow to zero when normalizing low-magnitude `float16` activations, producing `NaN` gradients. `ArthaLoss v2.0.0` accumulates vector norms in `float32` before casting back to the input `dtype`.
3. **LLM Sequence Readiness:** Unlike `nn.CosineEmbeddingLoss`, `ArthaLoss` natively processes 3D token sequences `(batch, seq_len, hidden_dim)` with token-level `attention_mask` filtering.
4. **Anti-Collapse in Contrastive Regimes:** When negative-pair repulsion is enabled (`contrastive_artha_loss.py`), hypersphere regularization prevents embeddings from collapsing into a narrow cone during self-supervised training.
