import torch
import torch.nn as nn
import torch.nn.functional as F
from artha_loss import ArthaLoss

torch.manual_seed(42)

def effective_rank(embeddings: torch.Tensor) -> float:
    # Measures representation collapse: higher = richer, non-collapsed vector space
    z = F.normalize(embeddings.float(), dim=-1)
    s = torch.linalg.svdvals(z)
    p = s / s.sum()
    entropy = -(p * (p + 1e-12).log()).sum()
    return torch.exp(entropy).item()

def run_benchmark(loss_type: str, steps: int = 300, dim: int = 128):
    # Synthetic semantic clusters (32 distinct intents) + noisy inputs
    centers = F.normalize(torch.randn(32, dim), dim=-1)
    model = nn.Sequential(
        nn.Linear(dim, dim * 2),
        nn.GELU(),
        nn.Linear(dim * 2, dim),
    ).to(torch.bfloat16)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    artha_fn = ArthaLoss(lambda_reg=0.5)
    cos_fn = nn.CosineEmbeddingLoss()

    nan_steps = 0
    for _ in range(steps):
        idx = torch.randint(0, 32, (64,))
        target = centers[idx].to(torch.bfloat16)
        noisy_input = (target + 0.6 * torch.randn_like(target)).to(torch.bfloat16)

        optimizer.zero_grad()
        pred = model(noisy_input)

        if loss_type == "artha":
            loss = artha_fn(pred, target)
        else:
            y_flag = torch.ones(pred.size(0), dtype=torch.bfloat16)
            loss = cos_fn(pred, target, y_flag)

        if torch.isnan(loss):
            nan_steps += 1
            continue

        loss.backward()
        optimizer.step()

    # Final evaluation on unseen noisy samples
    with torch.no_grad():
        eval_idx = torch.arange(32).repeat_interleave(16)
        eval_target = centers[eval_idx].to(torch.bfloat16)
        eval_pred = model((eval_target + 0.6 * torch.randn_like(eval_target)).to(torch.bfloat16))
        alignment = F.cosine_similarity(eval_pred.float(), eval_target.float(), dim=-1).mean().item()
        rank = effective_rank(eval_pred)

    return alignment, rank, nan_steps

cos_align, cos_rank, cos_nans = run_benchmark("cosine")
art_align, art_rank, art_nans = run_benchmark("artha")

print(f"CosineEmbeddingLoss -> Alignment: {cos_align:.4f} | Effective Rank: {cos_rank:.2f} | NaNs: {cos_nans}")
print(f"ArthaLoss (v2.0.0)  -> Alignment: {art_align:.4f} | Effective Rank: {art_rank:.2f} | NaNs: {art_nans}")
