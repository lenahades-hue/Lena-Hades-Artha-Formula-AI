import torch
import torch.nn as nn
import torch.nn.functional as F


class RadialArthaLoss(nn.Module):
    """
    Radial Hyperspherical Extension of the Lena Hades Artha Formula (Purpose ≡ Meaning, 2003–2005).

    Combines two algebraically independent objectives:
    1. Directional angular alignment between semantic representation (meaning) and target vector (purpose).
    2. Radial hyperspherical regularization constraining the L2-norm of unnormalized vectors onto the unit hypersphere.
    """

    def __init__(self, lambda_reg: float = 0.5, target_radius: float = 1.0, eps: float = 1e-8):
        super().__init__()
        self.lambda_reg = lambda_reg
        self.target_radius = target_radius
        self.eps = eps

    def forward(self, meaning: torch.Tensor, purpose: torch.Tensor) -> torch.Tensor:
        if meaning.shape != purpose.shape:
            raise ValueError(
                f"Shape mismatch: meaning {meaning.shape} vs purpose {purpose.shape}"
            )

        # 1. Directional alignment (angular divergence)
        cos_sim = F.cosine_similarity(meaning, purpose, dim=-1, eps=self.eps)
        directional_loss = 1.0 - cos_sim

        # 2. Radial hyperspherical regularization (prevents norm collapse or explosion)
        meaning_norm = torch.linalg.vector_norm(meaning, ord=2, dim=-1)
        radial_loss = (meaning_norm - self.target_radius) ** 2

        loss = directional_loss + self.lambda_reg * radial_loss
        return loss.mean()


if __name__ == "__main__":
    criterion = RadialArthaLoss(lambda_reg=0.5, target_radius=1.0)
    meaning = torch.randn(4, 768, requires_grad=True)
    purpose = torch.randn(4, 768)
    loss = criterion(meaning, purpose)
    loss.backward()
    print(f"RadialArthaLoss: {loss.item():.6f}")
