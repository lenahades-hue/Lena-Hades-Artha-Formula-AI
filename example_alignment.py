import torch
import torch.nn as nn
from artha_loss import ArthaLoss


def run_teleological_alignment(steps: int = 150, dim: int = 768, batch_size: int = 16):
    torch.manual_seed(42)

    # Target semantic purpose vector (fixed ground truth)
    purpose = torch.randn(batch_size, dim)

    # Initial unaligned semantic embeddings with arbitrary scale drift
    meaning = nn.Parameter(torch.randn(batch_size, dim) * 5.0)

    criterion = ArthaLoss(lambda_reg=0.5)
    optimizer = torch.optim.Adam([meaning], lr=0.05)

    print(f"{'Step':<8} | {'ArthaLoss':<12} | {'Cosine Sim':<12} | {'Norm Drift':<12}")
    print("-" * 52)

    for step in range(steps + 1):
        optimizer.zero_grad()
        loss = criterion(meaning, purpose)
        loss.backward()
        optimizer.step()

        if step % 30 == 0:
            with torch.no_grad():
                cos_sim = torch.nn.functional.cosine_similarity(meaning, purpose).mean().item()
                norm_drift = (meaning.norm(dim=-1) - purpose.norm(dim=-1)).abs().mean().item()
                print(f"{step:<8} | {loss.item():<12.6f} | {cos_sim:<12.4f} | {norm_drift:<12.4f}")


if __name__ == "__main__":
    run_teleological_alignment()
