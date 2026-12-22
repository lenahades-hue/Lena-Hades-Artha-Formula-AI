import torch
import torch.nn as nn
import torch.nn.functional as F


class ArthaLoss(nn.Module):
    """
    Implementation of the Lena Hades Artha Formula (Purpose ≡ Meaning)
    as a directional vector-space loss function for semantic alignment.

    Reference:
    Hades, L. (2005). Mathism Manifesto (MA-MA).
    Hades, L. (2026). The Lena Hades Artha Formula. DOI: 10.5281/zenodo.25503899
    """

    def __init__(self, lambda_reg: float = 0.5, eps: float = 1e-8):
        super().__init__()
        self.lambda_reg = lambda_reg
        self.eps = eps

    def forward(
        self,
        semantic_embedding: torch.Tensor,
        objective_vector: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes the Artha alignment loss between current semantic vectors
        and target objective vectors.

        Args:
            semantic_embedding: Tensor of shape (batch_size, embed_dim)
            objective_vector: Tensor of shape (batch_size, embed_dim)

        Returns:
            Scalar loss tensor enforcing Purpose ≡ Meaning.
        """
        e_norm = F.normalize(semantic_embedding, p=2, dim=-1, eps=self.eps)
        g_norm = F.normalize(objective_vector, p=2, dim=-1, eps=self.eps)

        directional_alignment = 1.0 - torch.sum(e_norm * g_norm, dim=-1)
        teleological_regularization = torch.sum((e_norm - g_norm) ** 2, dim=-1)

        loss = directional_alignment + self.lambda_reg * teleological_regularization
        return loss.mean()


if __name__ == "__main__":
    torch.manual_seed(42)
    batch_size, embed_dim = 8, 768

    meaning_vectors = torch.randn(batch_size, embed_dim, requires_grad=True)
    purpose_vectors = torch.randn(batch_size, embed_dim)

    criterion = ArthaLoss(lambda_reg=0.5)
    optimizer = torch.optim.Adam([meaning_vectors], lr=1e-2)

    for step in range(5):
        optimizer.zero_grad()
        loss = criterion(meaning_vectors, purpose_vectors)
        loss.backward()
        optimizer.step()
        print(f"Step {step + 1} | Artha Loss: {loss.item():.6f}")
