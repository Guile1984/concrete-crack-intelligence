"""Validação do fim de cada época do treino, conforme a A77 (item 3).

Funções puras, sem disco e sem torch. Para cada foto de validação, o mapa da
foto inteira remontada (resolução nativa) é binarizado em cada limiar da grade
``limiares_frangi``, sem limpeza de componentes, e vira contagens de pixels.
Depois, em cada limiar, tira-se a média por foto do Dice nas fotos com fissura
(A63); fica o limiar de maior média, e no empate o primeiro da grade, como no
ajuste do Frangi (A66). A precisão e o recall do registro (A79) usam a mesma
agregação, no limiar escolhido.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .agregacao import media
from .metricas import Contagens, contar, dice, precisao, recall
from .posprocessamento import binarizar, conferir_mapa


@dataclass(frozen=True, slots=True)
class ValidacaoEpoca:
    """O resultado da validação de uma época.

    Attributes:
        limiar: O limiar escolhido na grade.
        dice: Média por foto do Dice nas fotos com fissura, nesse limiar.
        precisao: Média por foto da precisão nas fotos com fissura em que ela
            é definida, nesse limiar; 0 se não for definida em nenhuma.
        recall: Média por foto do recall nas fotos com fissura, nesse limiar.
        n_fotos_com_fissura: Quantas fotos entraram nas médias.
        dice_por_limiar: A média do Dice em cada limiar, na ordem da grade.
    """

    limiar: float
    dice: float
    precisao: float
    recall: float
    n_fotos_com_fissura: int
    dice_por_limiar: tuple[float, ...]


def contagens_por_limiar(
    mapa: np.ndarray, gabarito: np.ndarray, limiares: Sequence[float]
) -> tuple[Contagens, ...]:
    """Binariza o mapa em cada limiar, sem limpeza, e conta os pixels.

    Args:
        mapa: Mapa de probabilidade da foto inteira, em [0, 1].
        gabarito: Máscara booleana da foto, do mesmo formato.
        limiares: Os limiares da grade.

    Returns:
        As contagens de cada limiar, na ordem da grade.

    Raises:
        ValueError: Se o mapa não cumprir o contrato do ``Segmentador``.
    """
    conferir_mapa(mapa, gabarito.shape)
    return tuple(contar(binarizar(mapa, limiar), gabarito) for limiar in limiares)


def resumir_validacao(
    contagens_por_foto: Sequence[Sequence[Contagens]], limiares: Sequence[float]
) -> ValidacaoEpoca:
    """Escolhe o limiar da época e calcula as médias do registro.

    Args:
        contagens_por_foto: Para cada foto de validação, as contagens de cada
            limiar, na ordem da grade (saída de ``contagens_por_limiar``).
        limiares: Os limiares da grade, em ordem crescente.

    Returns:
        O limiar escolhido, as três médias e as médias do Dice por limiar.

    Raises:
        ValueError: Se a grade estiver vazia ou fora de ordem, uma foto não
            tiver uma contagem por limiar, o gabarito de uma foto mudar entre
            limiares, ou nenhuma foto tiver fissura.
    """
    if not limiares:
        raise ValueError("A grade de limiares está vazia.")
    if any(a >= b for a, b in zip(limiares, limiares[1:], strict=False)):
        raise ValueError("Os limiares devem estar em ordem crescente.")
    for contagens in contagens_por_foto:
        if len(contagens) != len(limiares):
            raise ValueError("Cada foto deve ter uma contagem por limiar.")
        positivos = {c.vp + c.fn for c in contagens}
        totais = {c.vp + c.fp + c.fn + c.vn for c in contagens}
        if len(positivos) != 1 or len(totais) != 1:
            raise ValueError("O gabarito de uma foto não pode mudar entre limiares.")
    com_fissura = [c for c in contagens_por_foto if c[0].vp + c[0].fn > 0]
    if not com_fissura:
        raise ValueError("A validação precisa de pelo menos uma foto com fissura.")
    dices = tuple(
        float(media([dice(foto[i]) for foto in com_fissura]).valor or 0.0)
        for i in range(len(limiares))
    )
    escolhido = max(range(len(limiares)), key=lambda i: (dices[i], -i))
    media_precisao = media([precisao(foto[escolhido]) for foto in com_fissura])
    media_recall = media([recall(foto[escolhido]) for foto in com_fissura])
    return ValidacaoEpoca(
        limiar=limiares[escolhido],
        dice=dices[escolhido],
        precisao=media_precisao.valor if media_precisao.valor is not None else 0.0,
        recall=float(media_recall.valor or 0.0),
        n_fotos_com_fissura=len(com_fissura),
        dice_por_limiar=dices,
    )
