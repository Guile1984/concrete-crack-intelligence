"""Testes das regras de leitura das curvas (A79), sem torch e sem disco.

Os três cenários de Dice são os do gráfico inventado da Lição 3.13.
"""

from dataclasses import replace

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.leitura_curvas import (
    NAO_IDENTIFICADA,
    PLATO_ALTO,
    TREINO_CURTO,
    ParametrosLeitura,
    ler_configuracao,
    ler_seed,
)

PARAMETROS = ParametrosLeitura(
    queda_minima=REGRAS.queda_minima_curva,
    distancia_minima_pico_fim=REGRAS.distancia_minima_pico_fim,
    epocas_pico_tardio=REGRAS.epocas_pico_tardio,
    janela_treino_curto=REGRAS.janela_treino_curto,
    janela_plato=REGRAS.janela_plato,
    queda_relativa_plato=REGRAS.queda_relativa_plato,
    cldice_referencia=REGRAS.cldice_frangi_sem_limpeza,
    amplitude_maxima=REGRAS.amplitude_maxima_seeds,
)

# fmt: off
SAUDAVEL = [
    0.45, 0.523, 0.58, 0.624, 0.659, 0.685, 0.706, 0.723, 0.735, 0.745,
    0.753, 0.759, 0.764, 0.767, 0.77, 0.772, 0.774, 0.775, 0.776, 0.777,
    0.778, 0.778, 0.779, 0.779, 0.779, 0.779, 0.78, 0.78, 0.78, 0.78,
]
OVERFITTING = [
    0.44, 0.515, 0.571, 0.613, 0.644, 0.668, 0.686, 0.699, 0.709, 0.717,
    0.723, 0.727, 0.728, 0.728, 0.727, 0.726, 0.724, 0.723, 0.721, 0.719,
    0.717, 0.714, 0.712, 0.71, 0.707, 0.705, 0.702, 0.7, 0.697, 0.695,
]
UNDERFITTING = [
    0.28, 0.296, 0.312, 0.326, 0.34, 0.353, 0.365, 0.377, 0.388, 0.398,
    0.408, 0.417, 0.426, 0.434, 0.442, 0.45, 0.457, 0.463, 0.47, 0.476,
    0.481, 0.487, 0.492, 0.496, 0.501, 0.505, 0.509, 0.513, 0.517, 0.52,
]
# fmt: on
PERDA_CAINDO = [0.95**e for e in range(30)]
PERDA_PARADA = [0.6 + 0.4 * 0.5**e for e in range(30)]
SEM_NAO_FINITOS = [0] * 30


def ler(dice: list[float], perda: list[float] = PERDA_CAINDO):
    return ler_seed(dice, perda, SEM_NAO_FINITOS, PARAMETROS)


def test_saudavel_nao_declara_nada() -> None:
    leitura = ler(SAUDAVEL)
    assert leitura.epoca_pico == 27
    assert not leitura.overfitting
    assert not leitura.treino_curto
    assert not leitura.plato_alto


def test_overfitting_com_pico_na_epoca_13_e_queda_de_0_033() -> None:
    leitura = ler(OVERFITTING)
    assert leitura.epoca_pico == 13
    assert leitura.queda_apos_pico == pytest.approx(0.033)
    assert leitura.overfitting
    assert not leitura.treino_curto


def test_queda_com_perda_de_treino_subindo_nao_e_overfitting() -> None:
    perda_subindo = [1.0 - 0.02 * e for e in range(13)] + [
        0.76 + 0.01 * e for e in range(17)
    ]
    assert not ler(OVERFITTING, perda_subindo).overfitting


def test_treino_curto_com_subida_de_0_044_nas_ultimas_10_epocas() -> None:
    leitura = ler(UNDERFITTING)
    assert leitura.epoca_pico == 30
    assert leitura.treino_curto
    assert not leitura.overfitting


def test_janela_de_5_epocas_nao_veria_o_treino_curto() -> None:
    """A justificativa da janela de 10: em 5 épocas, a subida é de 0,019."""
    curta = replace(PARAMETROS, janela_treino_curto=5)
    assert not ler_seed(UNDERFITTING, PERDA_CAINDO, SEM_NAO_FINITOS, curta).treino_curto


def test_plato_alto_quando_a_perda_para_de_cair() -> None:
    assert ler(SAUDAVEL, PERDA_PARADA).plato_alto
    assert not ler(SAUDAVEL, PERDA_CAINDO).plato_alto


def test_instabilidade_numerica_com_um_passo_nao_finito() -> None:
    leitura = ler_seed(SAUDAVEL, PERDA_CAINDO, [0] * 29 + [1], PARAMETROS)
    assert leitura.instabilidade_numerica


def test_empate_no_pico_fica_com_a_epoca_mais_cedo() -> None:
    dice = [0.5] * 30
    dice[4] = dice[19] = 0.7
    assert ler(dice).epoca_pico == 5


def test_configuracao_que_supera_o_frangi_nao_tem_rotulo() -> None:
    leituras = [ler(SAUDAVEL)] * 3
    leitura = ler_configuracao(leituras, [0.82, 0.83, 0.84], PARAMETROS)
    assert not leitura.nao_supera_frangi
    assert leitura.rotulo_frangi is None


@pytest.mark.parametrize(
    ("seeds", "perda", "rotulo"),
    [
        ([UNDERFITTING] * 3, PERDA_CAINDO, TREINO_CURTO),
        ([SAUDAVEL] * 3, PERDA_PARADA, PLATO_ALTO),
        ([UNDERFITTING, SAUDAVEL, OVERFITTING], PERDA_CAINDO, NAO_IDENTIFICADA),
    ],
)
def test_rotulo_da_regra_3_pela_maioria_das_seeds(
    seeds: list[list[float]], perda: list[float], rotulo: str
) -> None:
    leituras = [ler(d, perda) for d in seeds]
    leitura = ler_configuracao(leituras, [0.79, 0.80, 0.79], PARAMETROS)
    assert leitura.cldice_medio == pytest.approx(0.79333, abs=1e-5)
    assert leitura.nao_supera_frangi
    assert leitura.rotulo_frangi == rotulo


def test_instabilidade_entre_seeds_pela_amplitude() -> None:
    leituras = [ler(SAUDAVEL)] * 3
    assert ler_configuracao(leituras, [0.80, 0.85, 0.82], PARAMETROS).instavel
    assert not ler_configuracao(leituras, [0.80, 0.81, 0.82], PARAMETROS).instavel


@pytest.mark.parametrize(
    ("dice", "perda", "nao_finitos", "trecho"),
    [
        (SAUDAVEL[:29], PERDA_CAINDO, SEM_NAO_FINITOS, "uma linha por época"),
        (SAUDAVEL[:10], PERDA_CAINDO[:10], [0] * 10, "menos épocas"),
        ([1.5] + SAUDAVEL[1:], PERDA_CAINDO, SEM_NAO_FINITOS, "Dice"),
        (SAUDAVEL, [0.0] + PERDA_CAINDO[1:], SEM_NAO_FINITOS, "positivas"),
    ],
)
def test_curvas_invalidas_sao_recusadas(
    dice: list[float], perda: list[float], nao_finitos: list[int], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        ler_seed(dice, perda, nao_finitos, PARAMETROS)


def test_configuracao_sem_clDice_para_cada_seed_e_recusada() -> None:
    with pytest.raises(ValueError, match="um clDice final por seed"):
        ler_configuracao([ler(SAUDAVEL)] * 3, [0.8, 0.8], PARAMETROS)
