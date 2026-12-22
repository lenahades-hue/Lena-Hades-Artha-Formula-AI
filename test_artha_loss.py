import torch
import pytest
from artha_loss import ArthaLoss


def test_perfect_alignment():
    """When meaning vector matches purpose vector, loss should be near zero."""
    criterion = ArthaLoss(lambda_reg=0.5)
    vec = torch.tensor([[1.0, 2.0, 3.0], [-0.5, 0.2, 0.8]])
    loss = criterion(vec, vec.clone())
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6), f"Expected ~0, got {loss.item()}"


def test_opposite_alignment():
    """Opposite vectors should yield maximum angular and hyperspherical penalty."""
    criterion = ArthaLoss(lambda_reg=0.5)
    meaning = torch.tensor([[1.0, 0.0, 0.0]])
    purpose = torch.tensor([[-1.0, 0.0, 0.0]])
    loss = criterion(meaning, purpose)
    # Cosine distance = 2.0; squared L2 distance on unit sphere = 4.0 -> 2.0 + 0.5 * 4.0 = 4.0
    assert torch.isclose(loss, torch.tensor(4.0), atol=1e-5), f"Expected ~4.0, got {loss.item()}"


def test_gradient_flow():
    """Ensure gradients backpropagate cleanly without NaNs."""
    criterion = ArthaLoss(lambda_reg=0.5)
    meaning = torch.randn(8, 768, requires_grad=True)
    purpose = torch.randn(8, 768)
    loss = criterion(meaning, purpose)
    loss.backward()

    assert meaning.grad is not None, "Gradients were not computed."
    assert not torch.isnan(meaning.grad).any(), "NaN detected in gradients."


def test_zero_vector_stability():
    """Epsilon should prevent division by zero on zero-initialized embeddings."""
    criterion = ArthaLoss(lambda_reg=0.5)
    meaning = torch.zeros(4, 128, requires_grad=True)
    purpose = torch.randn(4, 128)
    loss = criterion(meaning, purpose)
    loss.backward()

    assert not torch.isnan(loss), "Loss became NaN on zero input."
    assert not torch.isnan(meaning.grad).any(), "Gradients became NaN on zero input."
