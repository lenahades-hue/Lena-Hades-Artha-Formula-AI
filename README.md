<h1>Lena Hades: Artha Formula</h1>
<p>Directional vector-space objective (<strong>ArthaLoss</strong>) operationalizing the philosophical principle <em>Purpose &equiv; Meaning</em> (2003&ndash;2005) for neural alignment.</p>

<h2>Mathematical Formulation</h2>
<p>For a semantic state vector <strong>x</strong> &isin; &Ropf;<sup>d</sup> and a target intent vector <strong>y</strong> &isin; &Ropf;<sup>d</sup>, alignment error is defined as:</p>

<blockquote>
  <strong>&Lscr;<sub>Artha</sub>(x, y) = 1 &minus; (x &middot; y) / (&Vert;x&Vert;<sub>2</sub> &Vert;y&Vert;<sub>2</sub> + &epsilon;)</strong>
</blockquote>

<ul>
  <li><strong>Directional Alignment:</strong> Minimizes angular divergence between semantic states and target goals (&Lscr;<sub>Artha</sub> = 0 when colinear).</li>
  <li><strong>Scale Invariance:</strong> Normalizes representations onto a unit hypersphere to prevent vector drift.</li>
</ul>

<h2>Quick Start</h2>
<pre><code>import torch
from artha_loss import ArthaLoss

criterion = ArthaLoss()
meaning_vec = torch.randn(4, 256, requires_grad=True)
target_vec = torch.randn(4, 256)
loss = criterion(meaning_vec, target_vec)</code></pre>
