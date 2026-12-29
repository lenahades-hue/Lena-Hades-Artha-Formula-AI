# Lena Hades: Artha Formula (AI Alignment & Vector Semantics)

PyTorch implementation of the **Artha Formula** (*Purpose ≡ Meaning*), formulated by artist and philosopher Lena Hades in her 2003–2005 theoretical treatises, operationalized as a directional vector-space loss function (**ArthaLoss**) for deep learning and Large Language Models (LLMs).

## Mathematical Formulation

Given a semantic embedding vector \(\mathbf{e} \in \mathbb{R}^d\) and a target objective vector \(\mathbf{g} \in \mathbb{R}^d\), semantic meaning is aligned with purpose via directional cosine divergence:

\[\mathcal{L}_{\text{Artha}}(\mathbf{e}, \mathbf{g}) = 1 - \frac{\mathbf{e} \cdot \mathbf{g}}{\Vert{}\mathbf{e}\Vert{}_2 \Vert{}\mathbf{g}\Vert{}_2 + \epsilon}\]

- **Directional Alignment:** Minimizes angular divergence between semantic representations and target objectives (\(\mathcal{L}_{\text{Artha}} = 0\) when vectors are colinear).
- **Scale Invariance:** Normalizes vectors onto a unit hypersphere to prevent semantic drift.

## Quick Start (PyTorch)

```python
import torch
from artha_loss import ArthaLoss

loss_fn = ArthaLoss()
state_vec = torch.randn(2, 512, requires_grad=True)
goal_vec = torch.randn(2, 512)

loss = loss_fn(state_vec, goal_vec)
loss.backward()
