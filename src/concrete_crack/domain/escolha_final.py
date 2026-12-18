"""A medida dos finalistas na escolha final do S1, conforme a A77 (item 4).

Funções puras, sem disco e sem torch. Para cada foto de validação, o mapa de
um candidato é binarizado em cada limiar da grade ``limiares_frangi``, sem
limpeza de componentes, e vira contagens de pixels e de esqueleto, como no
ajuste do Frangi (A66); o clDice de cada limiar é a média por foto nas fotos
com fissura (A63), e fica o maior, com empate no primeiro limiar da grade.

Os candidatos de um treino são refeitos a partir das linhas do registro, pela
mesma regra que o treino usou (``atualizar_candidatos``), e conferidos contra
a marca ``entrou_candidatos`` de cada linha: o que a escolha mede é o que o
treino guardou (passo 11a, decisão 1).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .agregacao import ImagemAvaliada, resumir
from .candidatos import Candidato, atualizar_candidatos
from .leitura_curvas import LeituraSeed
from .metricas import contar, contar_esqueletos, esqueleto
from .posprocessamento import binarizar, conferir_mapa
from .registro_execucao import LinhaEpoca


def avaliar_mapa(
    foto: str,
    mapa: np.ndarray,
    gabarito: np.ndarray,
    limiares: Sequence[float],
    metodo_esqueleto: str,
) -> tuple[ImagemAvaliada, ...]:
    """Binariza o mapa em cada limiar, sem limpeza, e conta pixels e esqueletos.

    Args:
        foto: Identificador da foto.
        mapa: Mapa de probabilidade da foto inteira, em [0, 1].
        gabarito: Máscara booleana da foto, do mesmo formato.
        limiares: Os limiares da grade, em ordem crescente.
        metodo_esqueleto: ``REGRAS.metodo_esqueleto``.

    Returns:
        Uma imagem avaliada por limiar, na ordem da grade.

    Raises:
        ValueError: Se o mapa não cumprir o contrato do ``Segmentador`` ou a
            grade estiver vazia ou fora de ordem.
    """
    _conferir_grade(limiares)
    conferir_mapa(mapa, gabarito.shape)
    esqueleto_gabarito = esqueleto(gabarito, metodo_esqueleto)
    avaliadas = []
    for limiar in limiares:
        previsao = binarizar(mapa, limiar)
        avaliadas.append(
            ImagemAvaliada(
                foto,
                contar(previsao, gabarito),
                contar_esqueletos(
                    previsao,
                    gabarito,
                    esqueleto(previsao, metodo_esqueleto),
                    esqueleto_gabarito,
                ),
            )
        )
    return tuple(avaliadas)


def _conferir_grade(limiares: Sequence[float]) -> None:
    if not limiares:
        raise ValueError("A grade de limiares está vazia.")
    if any(a >= b for a, b in zip(limiares, limiares[1:], strict=False)):
        raise ValueError("Os limiares devem estar em ordem crescente.")


@dataclass(frozen=True, slots=True)
class MedidaCandidato:
    """O clDice de um candidato em cada limiar e o melhor deles.

    Attributes:
        candidato: O candidato medido.
        cldice_por_limiar: A média por foto do clDice em cada limiar, na ordem
            da grade; ``None`` onde nenhuma foto teve o clDice definido.
        indice_limiar: A posição do limiar de maior clDice.
        limiar: O limiar de maior clDice (só informativo: o limiar do S1 é o
            do Dice do candidato, A77).
    """

    candidato: Candidato
    cldice_por_limiar: tuple[float | None, ...]
    indice_limiar: int
    limiar: float

    @property
    def cldice(self) -> float:
        """O clDice do candidato: o do melhor limiar."""
        valor = self.cldice_por_limiar[self.indice_limiar]
        if valor is None:
            raise ValueError("O melhor limiar não tem clDice definido.")
        return valor


def medir_candidato(
    candidato: Candidato,
    avaliadas_por_foto: Sequence[Sequence[ImagemAvaliada]],
    limiares: Sequence[float],
) -> MedidaCandidato:
    """Resume as fotos de um candidato e escolhe o limiar de maior clDice.

    Args:
        candidato: O candidato medido.
        avaliadas_por_foto: Para cada foto, a saída de ``avaliar_mapa``.
        limiares: Os limiares da grade, em ordem crescente.

    Returns:
        O clDice de cada limiar e o melhor.

    Raises:
        ValueError: Se uma foto não tiver uma avaliação por limiar, misturar
            fotos, uma foto se repetir, ou nenhum limiar tiver clDice.
    """
    _conferir_grade(limiares)
    if not avaliadas_por_foto:
        raise ValueError("A medida precisa de pelo menos uma foto.")
    for avaliadas in avaliadas_por_foto:
        if len(avaliadas) != len(limiares):
            raise ValueError("Cada foto deve ter uma avaliação por limiar.")
        if len({a.imagem for a in avaliadas}) != 1:
            raise ValueError("As avaliações de uma foto não podem misturar fotos.")
    valores = tuple(
        resumir([avaliadas[i] for avaliadas in avaliadas_por_foto]).cldice.valor
        for i in range(len(limiares))
    )
    definidos = [i for i, valor in enumerate(valores) if valor is not None]
    if not definidos:
        raise ValueError("Nenhum limiar tem clDice definido.")
    melhor = max(definidos, key=lambda i: (valores[i], -i))
    return MedidaCandidato(candidato, valores, melhor, limiares[melhor])


def candidatos_do_registro(
    linhas: Sequence[LinhaEpoca], n_candidatos: int
) -> tuple[Candidato, ...]:
    """Refaz o top de candidatos pelas linhas do registro e confere as marcas.

    Args:
        linhas: As linhas das épocas, a partir da época 1.
        n_candidatos: ``REGRAS.n_candidatos_checkpoint``.

    Returns:
        O top final, do melhor para o pior Dice.

    Raises:
        ValueError: Sem linhas, ou se a marca ``entrou_candidatos`` de alguma
            linha não for a que a regra dá.
    """
    if not linhas:
        raise ValueError("O registro não tem épocas.")
    top: tuple[Candidato, ...] = ()
    for linha in linhas:
        novo = Candidato(linha.epoca, linha.dice_validacao, linha.limiar)
        atualizacao = atualizar_candidatos(top, novo, n_candidatos)
        if atualizacao.entrou != linha.entrou_candidatos:
            raise ValueError(
                f"A época {linha.epoca} está marcada como "
                f"{'candidata' if linha.entrou_candidatos else 'fora do top'}, "
                "e a regra dos candidatos (A77) diz o contrário."
            )
        top = atualizacao.candidatos
    return top


def texto_leitura_seed(leitura: LeituraSeed) -> str:
    """A leitura de uma seed pelas regras da A79, no texto das observações."""

    def sim_nao(valor: bool) -> str:
        return "sim" if valor else "não"

    return (
        f"Leitura da seed (A79): pico na época {leitura.epoca_pico} "
        f"(Dice {leitura.dice_pico:.4f}), queda após o pico "
        f"{leitura.queda_apos_pico:.4f}; overfitting (regra 1): "
        f"{sim_nao(leitura.overfitting)}; treino curto (regra 2): "
        f"{sim_nao(leitura.treino_curto)}; platô alto: "
        f"{sim_nao(leitura.plato_alto)}; instabilidade numérica (regra 5): "
        f"{sim_nao(leitura.instabilidade_numerica)}."
    )
