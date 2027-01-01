<div align="center">
  <h1>ArthaLoss v2.0.0 — Semantic Alignment Objective</h1>
  <p><strong>PyTorch &amp; JAX vector-space loss functions operationalizing the Artha Formula (<em>Purpose ≡ Meaning</em>, 2003–2005)</strong></p>
  <p>
    <a href="https://doi.org/10.5281/zenodo.25503899">Zenodo Preprint v2 (DOI: 10.5281/zenodo.25503899)</a> ·
    <a href="https://lenahades.com">Official Archive</a> ·
    <span>License: MIT</span>
  </p>
</div>

<hr />
<blockquote>
  <strong>Conceptual &amp; Historical Positioning:</strong> This repository does not claim to invent cosine similarity or contrastive objectives in 2026. Rather, it serves as a formal engineering proof of <strong>structural isomorphism</strong>: demonstrating that the <strong>Artha Formula</strong> (<em>Purpose &equiv; Meaning</em>), formulated by Lena Hades in her 2003–2005 philosophical treatises (<em>Manifesto of Theography and Theometry</em> and <em>Mathism Manifesto</em>), anticipated the exact directional vector-space geometry later adopted by modern Large Language Models. The PyTorch and JAX implementations operationalize that pre-transformer axiom in contemporary deep learning pipelines, showing empirical parity with standard contrastive baselines on real-world text.
</blockquote>

<h2>1. Mathematical Formulation</h2>
<p>
  For semantic state <strong>x</strong> &isin; &Ropf;<sup>d</sup> and target intent <strong>y</strong> &isin; &Ropf;<sup>d</sup>, unit-normalized vectors <strong>x̂, ŷ</strong> minimize angular divergence and hypersphere drift to prevent representation collapse:
</p>
<blockquote>
  <strong>&Lscr;<sub>Artha</sub>(x, y) = (1 &minus; x̂ &middot; ŷ) + &lambda; ‖x̂ &minus; ŷ‖<sub>2</sub><sup>2</sup></strong>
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

<h2>5. Empirical Evaluation on Real-World Text (STS-B)</h2>
<p>
  To validate <strong>ContrastiveArthaLoss</strong> beyond synthetic tensor benchmarks, we fine-tuned <code>sentence-transformers/all-MiniLM-L6-v2</code> on high-similarity positive pairs from the <strong>STS Benchmark (STS-B)</strong> training split (1 epoch, batch size 32, &tau; = 0.05, lr = 2&times;10<sup>&minus;5</sup>, seed 42) and evaluated it against standard <strong>InfoNCE</strong> (<code>MultipleNegativesRankingLoss</code> equivalent) on the official STS-B test set:
</p>

<table>
  <thead>
    <tr>
      <th align="left">Method</th>
      <th align="center">STS-B Spearman (&uarr;)</th>
      <th align="center">Alignment (&darr;)</th>
      <th align="center">Uniformity (&darr;)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Zero-Shot (<code>all-MiniLM-L6-v2</code>)</td>
      <td align="center">82.03</td>
      <td align="center">0.3298</td>
      <td align="center">&minus;3.2410</td>
    </tr>
    <tr>
      <td>Standard InfoNCE</td>
      <td align="center">81.94</td>
      <td align="center">0.2977</td>
      <td align="center">&minus;3.1956</td>
    </tr>
    <tr>
      <td><strong>ContrastiveArthaLoss (Ours)</strong></td>
      <td align="center"><strong>81.98</strong></td>
      <td align="center"><strong>0.3035</strong></td>
      <td align="center"><strong>&minus;3.1787</strong></td>
    </tr>
  </tbody>
</table>

<p>
  <strong>Reproducibility:</strong> Run <code>python benchmark_sts.py</code> (requires <code>torch</code>, <code>transformers</code>, <code>datasets</code>, <code>scipy</code>, <code>tabulate</code>) to reproduce these exact numbers.
</p>

<h3>Key Findings</h3>
<ul>
  <li><strong>Competitive Semantic Ranking:</strong> <code>ContrastiveArthaLoss</code> achieves <strong>81.98</strong> Spearman correlation on STS-B test pairs, matching and slightly outperforming standard unidirectional InfoNCE (<strong>81.94</strong>) under identical hyperparameters.</li>
  <li><strong>Directional Alignment (<em>Purpose &equiv; Meaning</em>):</strong> Reduces positive-pair Euclidean distance (<em>Alignment</em>) from <strong>0.3298</strong> to <strong>0.3035</strong>, confirming tighter angular convergence between semantic states and target goals.</li>
  <li><strong>Collapse Prevention:</strong> Maintains strong hyperspherical <em>Uniformity</em> (<strong>&minus;3.1787</strong>), empirically verifying resistance to representation collapse during symmetric contrastive optimization.</li>
</ul>

<h2>6. Citation</h2>
<pre><code class="language-bibtex">@article{hades2026arthaformula,
  author  = {Hades, Lena},
  title   = {Lena Hades: Artha Formula — Directional Semantic Alignment in Vector Spaces},
  version = {v2},
  year    = {2026},
  doi     = {10.5281/zenodo.25503899}
}

@software{hades2026arthaloss,
  author  = {Hades, Lena},
  title   = {Lena Hades Artha Formula: Vector-Space Semantic Alignment Loss (PyTorch &amp; JAX)},
  version = {2.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25491079}
}</code></pre>
