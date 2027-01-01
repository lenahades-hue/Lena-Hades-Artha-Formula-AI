import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
from scipy.stats import spearmanr
from tabulate import tabulate

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class ContrastiveArthaLoss(nn.Module):
    """Symmetric directional alignment loss operationalizing Purpose ≡ Meaning."""

    def __init__(self, temp: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.temp = temp
        self.eps = eps

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        u_n = u / (torch.norm(u, p=2, dim=-1, keepdim=True) + self.eps)
        v_n = v / (torch.norm(v, p=2, dim=-1, keepdim=True) + self.eps)
        logits = torch.matmul(u_n, v_n.T) / self.temp
        lbl = torch.arange(u.size(0), device=u.device)
        return 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))


class InfoNCELoss(nn.Module):
    """Standard unidirectional contrastive baseline."""

    def __init__(self, temp: float = 0.05):
        super().__init__()
        self.temp = temp

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        logits = torch.matmul(F.normalize(u, p=2, dim=-1), F.normalize(v, p=2, dim=-1).T) / self.temp
        return F.cross_entropy(logits, torch.arange(u.size(0), device=u.device))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.net = AutoModel.from_pretrained(MODEL_NAME)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.net(input_ids=ids, attention_mask=mask)[0]
        m = mask.unsqueeze(-1).expand(out.size()).float()
        return torch.sum(out * m, 1) / torch.clamp(m.sum(1), min=1e-9)

    @torch.no_grad()
    def encode(self, sents: list[str]) -> torch.Tensor:
        self.eval()
        res = []
        for i in range(0, len(sents), 64):
            e = self.tok(sents[i:i+64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
            res.append(F.normalize(self.forward(e["input_ids"], e["attention_mask"]), p=2, dim=-1).cpu())
        return torch.cat(res, 0)


def run_exp(name: str, loss_fn, train_pairs: list[tuple[str, str]], ds_test):
    torch.manual_seed(42)
    m = Encoder().to(DEVICE)
    if loss_fn is not None:
        opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
        loader = DataLoader(
            train_pairs,
            batch_size=32,
            shuffle=True,
            drop_last=True,
            collate_fn=lambda b: (
                m.tok([x[0] for x in b], padding=True, truncation=True, max_length=128, return_tensors="pt"),
                m.tok([x[1] for x in b], padding=True, truncation=True, max_length=128, return_tensors="pt"),
            ),
        )
        m.train()
        for e1, e2 in loader:
            opt.zero_grad()
            loss = loss_fn(
                m(e1["input_ids"].to(DEVICE), e1["attention_mask"].to(DEVICE)),
                m(e2["input_ids"].to(DEVICE), e2["attention_mask"].to(DEVICE)),
            )
            loss.backward()
            opt.step()

    u = m.encode([r["sentence1"] for r in ds_test])
    v = m.encode([r["sentence2"] for r in ds_test])
    sims = (u * v).sum(dim=1).numpy()
    stsb = round(spearmanr(sims, [r["score"] for r in ds_test]).statistic * 100, 2)

    pos = [i for i, r in enumerate(ds_test) if r["score"] >= 0.8]
    align = round((u[pos] - v[pos]).norm(p=2, dim=1).pow(2).mean().item(), 4)
    unif = round(torch.pdist(torch.cat([u[:256], v[:256]], 0), p=2).pow(2).mul(-2).exp().mean().log().item(), 4)
    return [name, stsb, align, unif]


if __name__ == "__main__":
    ds_train = load_dataset("sentence-transformers/stsb", split="train")
    ds_test = load_dataset("sentence-transformers/stsb", split="test")
    train_pairs = [(r["sentence1"], r["sentence2"]) for r in ds_train if r["score"] >= 0.8]

    rows = [
        run_exp("Zero-Shot (Baseline)", None, train_pairs, ds_test),
        run_exp("InfoNCE (Standard)", InfoNCELoss(), train_pairs, ds_test),
        run_exp("ContrastiveArthaLoss", ContrastiveArthaLoss(), train_pairs, ds_test),
    ]
    print("\n" + tabulate(rows, headers=["Method", "STS-B Spearman (↑)", "Alignment (↓)", "Uniformity (↓)"], tablefmt="github"))
