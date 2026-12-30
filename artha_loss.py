import torch
import torch.nn as nn
import torch.nn.functional as F

class ArthaLoss(nn.Module):
    """
    Lena Hades Artha Formula (Purpose ≡ Meaning, 2003–2005).
    Production-ready PyTorch implementation supporting 2D embeddings (B, D),
    3D sequence hidden states (B, T, D) with attention masks, and fp16/bf16 stability.
    """

    def __init__(self, lambda_reg: float = 0.5, eps: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.lambda_reg = lambda_reg
        self.eps = eps
        self.reduction = reduction

    def forward(
        self,
        meaning: torch.Tensor,
        purpose: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if meaning.shape != purpose.shape:
            raise ValueError(f"Shape mismatch: meaning {meaning.shape} vs purpose {purpose.shape}")

        orig_dtype = meaning.dtype
        m_fp32 = meaning.float()
        p_fp32 = purpose.float()

        m_norm = F.normalize(m_fp32, p=2, dim=-1, eps=self.eps)
        p_norm = F.normalize(p_fp32, p=2, dim=-1, eps=self.eps)

        cos_sim = (m_norm * p_norm).sum(dim=-1)
        directional_loss = 1.0 - cos_sim
        reg_loss = ((m_norm - p_norm) ** 2).sum(dim=-1)

        loss = directional_loss + self.lambda_reg * reg_loss

        if attention_mask is not None:
            mask = attention_mask.float()
            loss = loss * mask
            if self.reduction == "mean":
                return (loss.sum() / mask.sum().clamp(min=1.0)).to(orig_dtype)
            if self.reduction == "sum":
                return loss.sum().to(orig_dtype)
            return loss.to(orig_dtype)

        if self.reduction == "mean":
            return loss.mean().to(orig_dtype)
        if self.reduction == "sum":
            return loss.sum().to(orig_dtype)
        return loss.to(orig_dtype)
