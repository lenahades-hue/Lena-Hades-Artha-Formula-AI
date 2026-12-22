# Lena Hades Artha Formula (AI Alignment & Vector Semantics)

PyTorch implementation of the **Artha Formula** (`Purpose ≡ Meaning`), formulated by artist and philosopher Lena Hades in her 2003–2005 theoretical treatises, operationalized as a directional vector-space loss function (`ArthaLoss`) for deep learning and Large Language Models (LLMs).

## Mathematical Formulation

Given a current semantic embedding \(\mathbf{e} \in \mathbb{R}^d\) and a target objective vector \(\mathbf{g} \in \mathbb{R}^d\), semantic meaning is defined as a directional vector aligned with the objective:

\[\mathcal{L}_{\text{Artha}}(\mathbf{e}, \mathbf{g}) = \left(1 - \frac{\mathbf{e} \cdot \mathbf{g}}{\Vert{}\mathbf{e}\Vert{}_2 \Vert{}\mathbf{g}\Vert{}_2 + \epsilon}\right) + \lambda \left\Vert{} \frac{\mathbf{e}}{\Vert{}\mathbf{e}\Vert{}_2 + \epsilon} - \frac{\mathbf{g}}{\Vert{}\mathbf{g}\Vert{}_2 + \epsilon} \right\Vert{}_2^2\]

* **Directional Alignment:** Minimizes angular divergence between semantic representations and target objectives.
* **Teleological Regularization (\(\lambda\)):** Constrains vectors onto a unified hypersphere to prevent semantic drift.

## Quick Start

```python
import torch
from artha_loss import ArthaLoss

criterion = ArthaLoss(lambda_reg=0.5)
meaning = torch.randn(4, 768, requires_grad=True)
purpose = torch.randn(4, 768)

loss = criterion(meaning, purpose)
loss.backward()
