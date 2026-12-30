<div align="center">
  <h1>ArthaLoss v2.0.0 — Semantic Alignment Objective</h1>
  <p><strong>PyTorch &amp; JAX vector-space loss functions operationalizing the Artha Formula (<em>Purpose ≡ Meaning</em>, 2003–2005)</strong></p>
  <p>
    <a href="https://doi.org">Zenodo Preprint (DOI)</a> ·
    <a href="https://lenahades.com">Official Archive</a> ·
    <span>License: MIT</span>
  </p>
</div>

<hr />

<h2>1. Mathematical Formulation</h2>
<p>
  For semantic state <strong>x</strong> &isin; &Ropf;<sup>d</sup> and target intent <strong>y</strong> &isin; &Ropf;<sup>d</sup>, unit-normalized vectors <strong>x&#770;, y&#770;</strong> minimize angular divergence and hypersphere drift to prevent representation collapse:
</p>
<blockquote>
  <strong>&Lscr;<sub>Artha</sub>(x, y) = (1 &minus; x&#770; &middot; y&#770;) + &lambda; &#8214;x&#770; &minus; y&#770;&#8214;<sub>2</sub><sup>2</sup></strong>
</blockquote>

<h2>2. What’s New in v2.0.0 for ML Engineers</h2>
<ul>
  <li><strong>Sequence &amp; Mask Support:</strong> Native 3D tensor handling <code>(batch, seq_len, dim)</code> with token-level <code>attention_mask</code> filtering.</li>
  <li><strong>Mixed-Precision Stability:</strong> Internal <code>float32</code> norm accumulation eliminates <code>NaN</code> gradients in <code>fp16</code> and <code>bf16</code> training.</li>
  <li><strong>Compiler Ready:</strong> Verified compatibility with <code>torch.compile</code> and <code>@jax.jit</code>.</li>
</ul>

<h2>3. Quick Start (PyTorch)</h2>
<pre><code class="language-python">import torch
from artha_loss import ArthaLoss

criterion = ArthaLoss(lambda_reg=0.5)
hidden = torch.randn(4, 128, 768, dtype=torch.bfloat16, requires_grad=True)
target = torch.randn(4, 128, 768, dtype=torch.bfloat16)
mask = torch.ones(4, 128)

loss = criterion(hidden, target, attention_mask=mask)
loss.backward()</code></pre>

<h2>4. Quick Start (JAX)</h2>
<pre><code class="language-python">import jax
import jax.numpy as jnp
from artha_loss_jax import artha_loss

jit_loss = jax.jit(artha_loss)
key = jax.random.PRNGKey(0)
x = jax.random.normal(key, (4, 128, 768), dtype=jnp.bfloat16)
y = jax.random.normal(key, (4, 128, 768), dtype=jnp.bfloat16)
mask = jnp.ones((4, 128))

loss = jit_loss(x, y, lambda_reg=0.5, attention_mask=mask)</code></pre>

<h2>5. Citation</h2>
<pre><code class="language-bibtex">@software{hades2026arthaloss,
  author  = {Hades, Lena},
  title   = {Lena Hades Artha Formula: Vector-Space Semantic Alignment Loss (PyTorch &amp; JAX)},
  version = {2.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25491079}
}</code></pre>
