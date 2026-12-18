"""Testes da medida dos finalistas em domínio puro (passo 11a; A77, item 4).

Puros: rodam na job core. A foto de brinquedo tem 9 × 9 pixels e uma fissura
vertical de 1 pixel de largura e 7 de altura na coluna 4; o mapa dá 0,9 na
fissura e 0,3 num risco paralelo na coluna 1, fora dela. Contas à mão: no
limiar 0,25 entram os dois riscos (esqueleto da previsão com 14 pixels, 7
dentro do gabarito), clDice = 2 × 7 × 7 / (7 × 7 + 7 × 14) = 2/3; nos
limiares 0,5 e 0,75 só a fissura, clDice = 1.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from concrete_crack.domain.agregacao import ImagemAvaliada
from concrete_crack.domain.candidatos import Candidato
from concrete_crack.domain.escolha_final import (
    avaliar_mapa,
    candidatos_do_registro,
    medir_candidato,
    texto_leitura_seed,
)
from concrete_crack.domain.leitura_curvas import LeituraSeed
from concrete_crack.domain.metricas import Contagens, ContagensEsqueleto
from concrete_crack.infrastructure.registro_execucao_json import ler_registro
from test_sonda import linha

LIMIARES = (0.25, 0.5, 0.75)
CANDIDATO = Candidato(epoca=7, dice=0.8, limiar=0.45)
RAIZ_REAL = Path(__file__).resolve().parents[1]


def foto_de_brinquedo() -> tuple[np.ndarray, np.ndarray]:
    gabarito = np.zeros((9, 9), dtype=bool)
    gabarito[1:8, 4] = True
    mapa = np.zeros((9, 9))
    mapa[1:8, 4] = 0.9
    mapa[1:8, 1] = 0.3
    return mapa, gabarito


def avaliada(foto: str, n_p: int, com_fissura: bool = True) -> ImagemAvaliada:
    """Uma foto com clDice 2 n_p / (n_p + 10), ou sem fissura."""
    if not com_fissura:
        return ImagemAvaliada(
            foto, Contagens(0, 3, 0, 97), ContagensEsqueleto(0, 3, 0, 0)
        )
    return ImagemAvaliada(
        foto, Contagens(5, 0, 5, 90), ContagensEsqueleto(n_p, 10, 10, 10)
    )


def test_avaliar_mapa_conta_cada_limiar_sem_limpeza() -> None:
    mapa, gabarito = foto_de_brinquedo()
    baixo, medio, alto = avaliar_mapa("f", mapa, gabarito, LIMIARES, "zhang")
    assert baixo.pixels == Contagens(vp=7, fp=7, fn=0, vn=67)
    assert baixo.esqueletos == ContagensEsqueleto(n_p=7, d_p=14, n_s=7, d_s=7)
    assert medio.pixels == alto.pixels == Contagens(vp=7, fp=0, fn=0, vn=74)
    assert medio.esqueletos == ContagensEsqueleto(n_p=7, d_p=7, n_s=7, d_s=7)
    assert {a.imagem for a in (baixo, medio, alto)} == {"f"}


def test_avaliar_mapa_recusa_mapa_fora_do_contrato() -> None:
    _, gabarito = foto_de_brinquedo()
    with pytest.raises(ValueError, match="float"):
        avaliar_mapa("f", np.zeros((9, 9), dtype=np.uint8), gabarito, LIMIARES, "zhang")


def test_avaliar_mapa_recusa_grade_fora_de_ordem() -> None:
    mapa, gabarito = foto_de_brinquedo()
    with pytest.raises(ValueError, match="ordem crescente"):
        avaliar_mapa("f", mapa, gabarito, (0.5, 0.25), "zhang")


def test_medir_candidato_fica_com_o_maior_clDice() -> None:
    mapa, gabarito = foto_de_brinquedo()
    avaliadas = avaliar_mapa("f", mapa, gabarito, LIMIARES, "zhang")
    medida = medir_candidato(CANDIDATO, [avaliadas], LIMIARES)
    assert medida.cldice_por_limiar[0] == pytest.approx(2 / 3)
    assert medida.cldice_por_limiar[1:] == (1.0, 1.0)
    assert medida.indice_limiar == 1
    assert medida.limiar == 0.5
    assert medida.cldice == 1.0
    assert medida.candidato == CANDIDATO


def test_medir_candidato_faz_a_media_por_foto_so_com_fissura() -> None:
    fotos = [
        (avaliada("a", 10), avaliada("a", 5), avaliada("a", 0)),
        (avaliada("b", 5), avaliada("b", 10), avaliada("b", 0)),
        (avaliada("c", 0, False),) * 3,
    ]
    medida = medir_candidato(CANDIDATO, fotos, LIMIARES)
    assert medida.cldice_por_limiar == pytest.approx((5 / 6, 5 / 6, 0.0))
    assert medida.indice_limiar == 0


def test_medir_candidato_sem_clDice_definido_e_recusado() -> None:
    fotos = [(avaliada("c", 0, False),) * 3]
    with pytest.raises(ValueError, match="Nenhum limiar"):
        medir_candidato(CANDIDATO, fotos, LIMIARES)


@pytest.mark.parametrize(
    ("fotos", "trecho"),
    [
        ([(avaliada("a", 10),) * 2], "uma avaliação por limiar"),
        ([(avaliada("a", 10), avaliada("b", 10), avaliada("a", 10))], "misturar"),
        ([], "pelo menos uma foto"),
    ],
)
def test_medir_candidato_recusa_fotos_incoerentes(fotos, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        medir_candidato(CANDIDATO, fotos, LIMIARES)


def linha_com(epoca: int, dice: float, entrou: bool):
    return dataclasses.replace(
        linha(epoca, 1.0), dice_validacao=dice, limiar=0.45, entrou_candidatos=entrou
    )


def test_candidatos_do_registro_refaz_o_top() -> None:
    dices = (0.5, 0.6, 0.55, 0.7, 0.4)
    marcas = (True, True, True, True, False)
    linhas = [
        linha_com(e, d, m)
        for e, (d, m) in enumerate(zip(dices, marcas, strict=True), 1)
    ]
    top = candidatos_do_registro(linhas, 3)
    assert [c.epoca for c in top] == [4, 2, 3]
    assert [c.dice for c in top] == [0.7, 0.6, 0.55]


def test_marca_que_contradiz_a_regra_e_recusada() -> None:
    linhas = [linha_com(1, 0.5, True), linha_com(2, 0.4, False)]
    with pytest.raises(ValueError, match="época 2 está marcada como fora do top"):
        candidatos_do_registro(linhas, 2)


def test_registro_sem_epocas_e_recusado() -> None:
    with pytest.raises(ValueError, match="não tem épocas"):
        candidatos_do_registro([], 3)


def test_candidatos_do_registro_real_da_parte_2() -> None:
    registro = ler_registro(RAIZ_REAL / "experiments" / "sonda_epocas_l4.json")
    top = candidatos_do_registro(registro.andamento.epocas, 3)
    assert [(c.epoca, round(c.dice, 4), c.limiar) for c in top] == [
        (1, 0.8666, 0.75),
        (2, 0.8486, 0.35),
    ]


def test_texto_da_leitura_da_seed() -> None:
    leitura = LeituraSeed(
        epoca_pico=23,
        dice_pico=0.88123,
        queda_apos_pico=0.0031,
        overfitting=False,
        treino_curto=False,
        plato_alto=True,
        instabilidade_numerica=False,
    )
    assert texto_leitura_seed(leitura) == (
        "Leitura da seed (A79): pico na época 23 (Dice 0.8812), queda após o pico "
        "0.0031; overfitting (regra 1): não; treino curto (regra 2): não; platô "
        "alto: sim; instabilidade numérica (regra 5): não."
    )
