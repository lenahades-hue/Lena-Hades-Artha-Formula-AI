<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ArthaLoss v2.0.0 — Lena Hades Artha Formula (PyTorch & JAX)</title>
  <meta name="description" content="Production-ready PyTorch and JAX loss functions operationalizing the Lena Hades Artha Formula (Purpose ≡ Meaning, 2003–2005) for LLM semantic alignment." />
  <style>
    :root {
      --bg: #0d1117;
      --surface: #161b22;
      --border: #30363d;
      --text: #e6edf3;
      --muted: #8b949e;
      --accent: #58a6ff;
      --gold: #d29922;
      --code-bg: #010409;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.65;
    }
    .container {
      max-width: 920px;
      margin: 0 auto;
      padding: 40px 20px 80px;
    }
    header {
      border-bottom: 1px solid var(--border);
      padding-bottom: 28px;
      margin-bottom: 32px;
    }
    .badge {
      display: inline-block;
      background: rgba(88, 166, 255, 0.15);
      color: var(--accent);
      border: 1px solid rgba(88, 166, 255, 0.4);
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.85rem;
      font-weight: 600;
      margin-bottom: 12px;
    }
    h1 {
      margin: 0 0 10px;
      font-size: 2.1rem;
      line-height: 1.25;
    }
    .subtitle {
      color: var(--muted);
      font-size: 1.08rem;
      margin: 0 0 18px;
    }
    .links a {
      display: inline-block;
      margin-right: 12px;
      margin-bottom: 8px;
      padding: 7px 14px;
      border-radius: 6px;
      text-decoration: none;
      font-size: 0.92rem;
      font-weight: 600;
      border: 1px solid var(--border);
      color: var(--text);
      background: var(--surface);
    }
    .links a.primary {
      background: #238636;
      border-color: #2ea043;
      color: #ffffff;
    }
    section {
      margin-bottom: 36px;
    }
    h2 {
      font-size: 1.4rem;
      border-bottom: 1px solid var(--border);
      padding-bottom: 8px;
      margin-bottom: 16px;
    }
    .formula-box {
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--gold);
      border-radius: 8px;
      padding: 18px 20px;
      font-family: "Cambria Math", "Times New Roman", serif;
      font-size: 1.25rem;
      text-align: center;
      margin: 18px 0;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
      gap: 16px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
    }
    .card h3 {
      margin: 0 0 8px;
      font-size: 1.05rem;
      color: var(--accent);
    }
    .card p {
      margin: 0;
      font-size: 0.94rem;
      color: var(--muted);
    }
    pre {
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
      overflow-x: auto;
      font-size: 0.88rem;
      line-height: 1.5;
      color: #c9d1d9;
    }
    code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }
    footer {
      border-top: 1px solid var(--border);
      padding-top: 20px;
      color: var(--muted);
      font-size: 0.9rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <span class="badge">Release v2.0.0 · Production ML</span>
      <h1>Lena Hades: ArthaLoss (Purpose ≡ Meaning)</h1>
      <p class="subtitle">
        Directional, radial, and contrastive vector-space loss functions in PyTorch &amp; JAX operationalizing the 2003–2005 <em>Mathism Manifesto</em> axiom for LLM alignment and representation stability.
      </p>
      <div class="links">
        <a class="primary" href="https://github.com">GitHub Repository</a>
        <a href="https://doi.org">Zenodo Preprint (DOI)</a>
        <a href="https://lenahades.com">Official Archive</a>
      </div>
    </header>

    <section>
      <h2>1. Theoretical &amp; Mathematical Foundation</h2>
      <p>
        Formulated across the <em>Manifesto of Theography and Theometry</em> (2003) and the <em>Mathism Manifesto</em> (2005), the <strong>Artha Axiom</strong> states that semantic meaning is not a static lexical label, but a directional trajectory aligned toward an objective (<em>Purpose ≡ Meaning</em>).
      </p>
      <div class="formula-box">
        ℒ<sub>Artha</sub>(x, y) = (1 − x̂ · ŷ) + λ ‖x̂ − ŷ‖<sub>2</sub><sup>2</sup>, &nbsp;&nbsp; where x̂ = x / (‖x‖<sub>2</sub> + ε)
      </div>
      <p>
        Projecting representations onto a unit hypersphere prevents vector drift and mitigates <strong>representation collapse</strong> during deep neural network and LLM training.
      </p>
    </section>

    <section>
      <h2>2. What’s New in v2.0.0 for ML Engineers</h2>
      <div class="grid">
        <div class="card">
          <h3>Sequence &amp; Mask Support</h3>
          <p>Native handling of 3D LLM hidden states <code>(batch, seq_len, dim)</code> with token-level <code>attention_mask</code> filtering.</p>
        </div>
        <div class="card">
          <h3>Mixed-Precision Safety</h3>
          <p>Internal <code>float32</code> norm accumulation eliminates <code>NaN</code> gradients under <code>fp16</code> and <code>bf16</code> training.</p>
        </div>
        <div class="card">
          <h3>Compiler &amp; Pip Ready</h3>
          <p>Verified compatibility with <code>torch.compile</code> and <code>@jax.jit</code>, installable directly via <code>pyproject.toml</code>.</p>
        </div>
      </div>
    </section>

    <section>
      <h2>3. Quick Start — PyTorch (v2.0.0)</h2>
      <pre><code>import torch
from artha_loss import ArthaLoss

criterion = ArthaLoss(lambda_reg=0.5)
hidden = torch.randn(4, 128, 768, dtype=torch.bfloat16, requires_grad=True)
target = torch.randn(4, 128, 768, dtype=torch.bfloat16)
mask = torch.ones(4, 128)

loss = criterion(hidden, target, attention_mask=mask)
loss.backward()</code></pre>
    </section>

    <section>
      <h2>4. Quick Start — JAX (v2.0.0)</h2>
      <pre><code>import jax
import jax.numpy as jnp
from artha_loss_jax import artha_loss

jit_loss = jax.jit(artha_loss)
key = jax.random.PRNGKey(0)
x = jax.random.normal(key, (4, 128, 768), dtype=jnp.bfloat16)
y = jax.random.normal(key, (4, 128, 768), dtype=jnp.bfloat16)
mask = jnp.ones((4, 128))

loss = jit_loss(x, y, lambda_reg=0.5, attention_mask=mask)</code></pre>
    </section>

    <section>
      <h2>5. Installation</h2>
      <pre><code>pip install git+https://github.com</code></pre>
    </section>

    <footer>
      <p>© 2003–2026 Lena Hades. Code released under the MIT License. Preprint DOI: 10.5281/zenodo.25491079.</p>
    </footer>
  </div>
</body>
</html>
