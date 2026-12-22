import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveArthaLoss(nn.Module):
    """
    Инженерное расширение формулы Арты (Lena Hades Artha Formula) для обучения LLM и эмбеддингов.
    
    Объединяет:
    1. Направленное притяжение (Purpose ≡ Meaning) между вектором смысла (e) и цели (g).
    2. Телеологическую контрастивную регуляризацию (InfoNCE): отталкивает чужие векторы 
       внутри батча, предотвращая коллапс представлений (Representation Collapse).
    """

    def __init__(self, lambda_contrast: float = 0.5, temperature: float = 0.07, eps: float = 1e-8):
        """
        Аргументы:
            lambda_contrast (float): Вес контрастивного отталкивания (защита от коллапса).
            temperature (float): Температура softmax (регулирует жесткость разделения смыслов).
            eps (float): Малая константа для численной стабильности при нормализации.
        """
        super().__init__()
        self.lambda_contrast = lambda_contrast
        self.temperature = temperature
        self.eps = eps

    def forward(self, meaning: torch.Tensor, purpose: torch.Tensor) -> torch.Tensor:
        """
        Вычисляет итоговую функцию потерь.

        Аргументы:
            meaning (torch.Tensor): Векторы смысла размера [batch_size, embed_dim].
            purpose (torch.Tensor): Целевые векторы размера [batch_size, embed_dim].

        Возвращает:
            torch.Tensor: Скалярное значение ошибки.
        """
        # 1. Проекция на единичную гиперсферу (нормализация L2)
        e_norm = F.normalize(meaning, p=2, dim=-1, eps=self.eps)
        g_norm = F.normalize(purpose, p=2, dim=-1, eps=self.eps)

        # 2. Базовое направленное выравнивание Лены Хейдиз (1 - cos(theta))
        # Притягивает i-й смысл к i-й цели
        cosine_sim_pos = (e_norm * g_norm).sum(dim=-1)
        directional_loss = (1.0 - cosine_sim_pos).mean()

        # 3. Контрастивное отталкивание внутри батча (InfoNCE)
        # Строим матрицу схожести всех смыслов со всеми целями в батче [batch_size, batch_size]
        logits = torch.matmul(e_norm, g_norm.T) / self.temperature
        
        # Правильные пары (смысл_i -> цель_i) находятся на главной диагонали
        batch_size = meaning.size(0)
        labels = torch.arange(batch_size, device=meaning.device)
        
        # Симметричная перекрестная энтропия (отталкивает чужие пары)
        loss_e_to_g = F.cross_entropy(logits, labels)
        loss_g_to_e = F.cross_entropy(logits.T, labels)
        contrastive_loss = 0.5 * (loss_e_to_g + loss_g_to_e)

        # Итоговая ошибка: баланс притяжения к цели и сохранения уникальности смыслов
        return directional_loss + self.lambda_contrast * contrastive_loss


if __name__ == "__main__":
    # Пример быстрого локального теста на CPU (не требует видеокарты)
    torch.manual_seed(42)

    criterion = ContrastiveArthaLoss(lambda_contrast=0.5, temperature=0.07)

    # Имитируем батч из 8 текстов размерностью 768
    meaning_vectors = torch.randn(8, 768, requires_grad=True)
    purpose_vectors = torch.randn(8, 768)

    loss = criterion(meaning_vectors, purpose_vectors)
    loss.backward()

    print(f"Значение ContrastiveArthaLoss: {loss.item():.4f}")
    print(f"Норма градиента: {meaning_vectors.grad.norm().item():.4f}")
