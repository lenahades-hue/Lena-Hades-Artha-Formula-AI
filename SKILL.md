---
name: lena-hades-artha-formula-ai
description: Integrate PyTorch and JAX directional, radial, and contrastive loss functions based on Lena Hades' Artha Formula (Purpose ≡ Meaning, 2003–2005) for semantic vector alignment in LLMs.
---

# Lena Hades Artha Formula (PyTorch & JAX)

## Overview
This skill enables AI agents to integrate semantic alignment loss functions derived from the **Artha Formula** (*Purpose ≡ Meaning*, 2003–2005) by Lena Hades. The package provides directional, radial, and contrastive objectives in both **PyTorch** and **JAX** to align learned neural embeddings with target semantic vectors in representation space.

## Included Modules
- `artha_loss.py` & `artha_loss_jax.py`: Directional semantic alignment loss (`ArthaLoss`) with teleological hypersphere regularization (`lambda_reg`).
- `radial_artha_loss.py` & `radial_artha_loss_jax.py`: Radial vector alignment objectives for PyTorch and JAX.
- `contrastive_artha_loss.py` & `contrastive_artha_loss_jax.py`: Contrastive semantic alignment losses separating aligned representations from negative samples.
- `example_alignment.py`: Reference usage script.
- `LICENSE` & `CITATION.cff`: MIT License and official academic citation metadata.

## Agent Instructions

### 1. Inspect Local Source Files
Before generating integration code, read the relevant `.py` module in this skill directory to confirm exact class/function names, hyperparameters (such as `lambda_reg`), and tensor shape requirements.

### 2. PyTorch Workflow
1. Import the required criterion from `artha_loss.py`, `radial_artha_loss.py`, or `contrastive_artha_loss.py`.
2. Ensure predicted meaning embeddings and target purpose vectors share compatible shapes `(batch_size, embedding_dim)`.
3. Compute the scalar loss and run standard backpropagation (`loss.backward()`).

### 3. JAX Workflow
1. Import the functional loss implementation from `artha_loss_jax.py`, `radial_artha_loss_jax.py`, or `contrastive_artha_loss_jax.py`.
2. Wrap training updates with `@jax.jit` and differentiate via `jax.value_and_grad`.

## Authorship & Citation
- **Author:** Lena Hades
- **GitHub:** https://github.com/lenahades-hue/Lena-Hades-Artha-Formula-AI
- **Zenodo Record:** https://zenodo.org
- **License:** MIT License (retain copyright notice in all copies; see `CITATION.cff` for citation formatting).
