"""Testes da regra de decisão do experimento de resolução (passo 16d; A97).

Puros: rodam na job core. Cada caso é um par de intervalos escrito à mão, com
os valores exatamente nos limites da regra.
"""

import pytest

from concrete_crack.domain.bootstrap import Intervalo
from concrete_crack.domain.regra_resolucao import (
    INCONCLUSIVO,
    NATIVA_MELHOR,
    SEM_DIFERENCA,
    SUBSTITUI,
    julgar,
)

DICE_BOM = (0.0, -0.002, 0.002)


def veredito(cldice: tuple, dice: tuple = DICE_BOM):
    return julgar(Intervalo(*cldice), Intervalo(*dice), 0.005, 0.005)


def test_as_tres_condicoes_juntas_substituem() -> None:
    v = veredito((0.005, 0.0001, 0.010))
    assert (v.ganho, v.acima_de_zero, v.dice_preservado) == (True, True, True)
    assert v.substitui and v.rotulo == SUBSTITUI and not v.so_o_dice_falhou


@pytest.mark.parametrize(
    ("cldice", "dice", "falhou", "rotulo"),
    [
        ((0.0049, 0.0001, 0.010), DICE_BOM, "ganho", INCONCLUSIVO),
        ((0.006, 0.0, 0.012), DICE_BOM, "acima_de_zero", INCONCLUSIVO),
        ((0.006, 0.001, 0.011), (0.0, -0.005, 0.01), "dice_preservado", INCONCLUSIVO),
    ],
)
def test_uma_condicao_que_falhe_mantem_a_nativa(
    cldice: tuple, dice: tuple, falhou: str, rotulo: str
) -> None:
    v = veredito(cldice, dice)
    condicoes = ("ganho", "acima_de_zero", "dice_preservado")
    assert [n for n in condicoes if not getattr(v, n)] == [falhou]
    assert not v.substitui and v.rotulo == rotulo
    assert v.so_o_dice_falhou == (falhou == "dice_preservado")


@pytest.mark.parametrize(
    ("cldice", "rotulo"),
    [
        ((-0.010, -0.015, -0.0001), NATIVA_MELHOR),
        ((-0.002, -0.004, -0.001), NATIVA_MELHOR),  # o primeiro que couber
        ((0.0, -0.005, 0.005), SEM_DIFERENCA),
        ((0.002, 0.001, 0.004), SEM_DIFERENCA),
        ((-0.003, -0.0051, 0.001), INCONCLUSIVO),
        ((0.003, -0.001, 0.0051), INCONCLUSIVO),
        ((-0.006, -0.012, 0.0), INCONCLUSIVO),
    ],
)
def test_o_rotulo_da_nativa_e_o_primeiro_que_couber(cldice: tuple, rotulo: str) -> None:
    v = veredito(cldice)
    assert v.rotulo == rotulo and not v.substitui
