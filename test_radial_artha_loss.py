import torch
import pytest
from radial_artha_loss import RadialArthaLoss


def test_perfect_alignment_and_unit_radius():
    criterion = RadialArthaLoss(lambda_reg=0.5, target_radius=1.0)
    purpose = torch.tensor([[1.0, 0.0, 0.0]])
    meaning = torch.tensor([[1.0, 0.0, 0.0]])
    loss = criterion(meaning, purpose)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6)


def test_opposite_alignment_unit_radius():
    criterion = RadialArthaLoss(lambda_reg=0.5, target_radius=1.0)
    purpose = torch.tensor([[1.0, 0.0, 0.0]])
    meaning = torch.tensor([[-1.0, 0.0, 0.0]])
    loss = criterion(meaning, purpose)
    assert torch.isclose(loss, torch.tensor(2.0), atol=1e-6)


def test_radial_penalty_independence():
    # Vectors are perfectly aligned (angle = 0), but norm of meaning is 3.0 instead of 1.0
    lambda_reg = 0.5
    criterion = RadialArthaLoss(lambda_reg=lambda_reg, target_radius=1.0)
    purpose = torch.tensor([[1.0, 0.0, 0.0]])
    meaning = torch.tensor([[3.0, 0.0, 0.0]])
    # Expected: directional_loss = 0.0, radial_loss = (3.0 - 1.0)^2 = 4.0 -> total = 0.5 * 4.0 = 2.0
    loss = criterion(meaning, purpose)
    assert torch.isclose(loss, torch.tensor(2.0), atol=1e-6)


def test_gradient_flow():
    criterion = RadialArthaLoss(lambda_reg=0.5, target_radius=1.0)
    meaning = torch.randn(8, 128, requires_grad=True)
    purpose = torch.randn(8, 128)
    loss = criterion(meaning, purpose)
    loss.backward()
    assert meaning.grad is not None
    assert not torch.isnan(meaning.grad).any()


def test_shape_mismatch_raises():
    criterion = RadialArthaLoss()
    meaning = torch.randn(4, 64)
    purpose = torch.randn(4, 128)
    with pytest.raises(ValueError):
        criterion(meaning, purpose)


if __name__ == "__main__":
    test_perfect_alignment_and_unit_radius()
    test_opposite_alignment_unit_radius()
    test_radial_penalty_independence()
    test_gradient_flow()
    test_shape_mismatch_raises()
    print("All RadialArthaLoss tests passed successfully!")
