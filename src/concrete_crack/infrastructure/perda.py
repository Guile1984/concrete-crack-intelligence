"""Perda de treino da U-Net: BCE mais Dice soft somada no lote (A71).

A BCE é calculada sobre os logits (``binary_cross_entropy_with_logits``, que
junta a sigmoide e o logaritmo de forma estável) e tirada a média de todos os
pixels do lote. A Dice soft usa as probabilidades σ(logit) e soma as três
parcelas de todos os tiles do lote numa conta só, para o erro pesar pelo seu
tamanho e não pelo tile onde caiu.
"""

import torch
from torch import nn
from torch.nn import functional


def dice_soft(
    probabilidades: torch.Tensor, alvo: torch.Tensor, epsilon: float
) -> torch.Tensor:
    """Calcula a Dice soft do lote inteiro.

    (2 Σ p·y + ε) / (Σ p + Σ y + ε), com as somas sobre todos os pixels de
    todos os tiles.

    Args:
        probabilidades: Probabilidades de fissura em [0, 1].
        alvo: Gabarito com 0 (fundo) e 1 (fissura), do mesmo formato.
        epsilon: Constante que evita 0/0; com ela, um lote sem fissura e sem
            marcação vale 1.

    Returns:
        A Dice soft, um tensor de um só valor.

    Raises:
        ValueError: Se os formatos forem diferentes.
    """
    if probabilidades.shape != alvo.shape:
        raise ValueError(
            f"Formatos diferentes: probabilidades {tuple(probabilidades.shape)}, "
            f"alvo {tuple(alvo.shape)}."
        )
    intersecao = (probabilidades * alvo).sum()
    return (2 * intersecao + epsilon) / (probabilidades.sum() + alvo.sum() + epsilon)


class PerdaBceDice(nn.Module):
    """Perda = peso_bce × BCE + peso_dice × (1 − Dice soft no lote)."""

    def __init__(
        self,
        peso_bce: float,
        peso_dice: float,
        epsilon_dice: float,
        peso_positivo_bce: float,
    ) -> None:
        """Guarda os pesos e os parâmetros pré-registrados (A71).

        Args:
            peso_bce: Peso da BCE.
            peso_dice: Peso da perda Dice.
            epsilon_dice: ε da Dice soft.
            peso_positivo_bce: Peso extra da fissura na BCE; 1 é sem peso extra.
        """
        super().__init__()
        self.peso_bce = peso_bce
        self.peso_dice = peso_dice
        self.epsilon_dice = epsilon_dice
        self.peso_positivo_bce = peso_positivo_bce

    def componentes(
        self, logits: torch.Tensor, alvo: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calcula a BCE e a Dice soft do lote, separadas (para o registro).

        Args:
            logits: Saída da U-Net, formato (N, 1, H, W).
            alvo: Gabarito com 0 e 1, do mesmo formato, em ponto flutuante.

        Returns:
            (BCE, Dice soft).

        Raises:
            ValueError: Se os formatos forem diferentes ou o alvo tiver
                valores além de 0 e 1.
        """
        if logits.shape != alvo.shape:
            raise ValueError(
                f"Formatos diferentes: logits {tuple(logits.shape)}, "
                f"alvo {tuple(alvo.shape)}."
            )
        if not ((alvo == 0) | (alvo == 1)).all():
            raise ValueError("O alvo deve ter só 0 (fundo) e 1 (fissura).")
        peso_positivo = torch.tensor(
            self.peso_positivo_bce, dtype=logits.dtype, device=logits.device
        )
        bce = functional.binary_cross_entropy_with_logits(
            logits, alvo, pos_weight=peso_positivo
        )
        dice = dice_soft(torch.sigmoid(logits), alvo, self.epsilon_dice)
        return bce, dice

    def forward(self, logits: torch.Tensor, alvo: torch.Tensor) -> torch.Tensor:
        """Calcula a perda total do lote."""
        bce, dice = self.componentes(logits, alvo)
        return self.peso_bce * bce + self.peso_dice * (1 - dice)
