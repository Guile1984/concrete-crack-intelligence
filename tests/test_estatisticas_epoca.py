"""Testes das estatísticas do treino de uma época (A79, item 2; decisão 1 do 9a).

Funções puras: rodam na job core. Os passos são ilustrativos: quatro passos
finitos de perdas BCE 0,4, 0,2, 0,3 e 0,1 e Dice 0,6, 0,5, 0,4 e 0,3.
"""

import math

import pytest

from concrete_crack.domain.estatisticas_epoca import (
    Passo,
    linha_da_epoca,
    resumir_passos,
)
from concrete_crack.domain.validacao_epoca import ValidacaoEpoca

FINITOS = [
    Passo(0.4, 0.6, False),
    Passo(0.2, 0.5, False),
    Passo(0.3, 0.4, False),
    Passo(0.1, 0.3, False),
]


def test_medias_dos_lotes_finitos() -> None:
    estatisticas = resumir_passos(FINITOS)
    assert estatisticas.perda_bce == pytest.approx(0.25)
    assert estatisticas.perda_dice == pytest.approx(0.45)
    assert estatisticas.perda_total == pytest.approx(0.70)
    assert estatisticas.passos == 4
    assert estatisticas.passos_nao_finitos == 0
    assert estatisticas.passos_pulados_escalador == 0


@pytest.mark.parametrize(
    "estranho", [Passo(math.nan, 0.5, False), Passo(0.3, math.inf, False)]
)
def test_passo_nao_finito_fica_fora_das_medias_e_e_contado(estranho: Passo) -> None:
    estatisticas = resumir_passos([*FINITOS[:2], estranho, *FINITOS[2:]])
    assert estatisticas.perda_bce == pytest.approx(0.25)
    assert estatisticas.perda_total == pytest.approx(0.70)
    assert estatisticas.passos == 5
    assert estatisticas.passos_nao_finitos == 1


def test_passo_pulado_pelo_escalador_entra_nas_medias_e_e_contado() -> None:
    pulado = Passo(0.5, 0.5, True)
    estatisticas = resumir_passos([*FINITOS, pulado])
    assert estatisticas.perda_bce == pytest.approx((0.4 + 0.2 + 0.3 + 0.1 + 0.5) / 5)
    assert estatisticas.passos_pulados_escalador == 1
    assert estatisticas.passos_nao_finitos == 0


def test_passo_nao_finito_nao_pode_ser_pulado_pelo_escalador() -> None:
    with pytest.raises(ValueError, match="antes do GradScaler"):
        Passo(math.nan, 0.5, True)


def test_epoca_sem_passos_ou_sem_passo_finito_e_recusada() -> None:
    with pytest.raises(ValueError, match="não teve passos"):
        resumir_passos([])
    with pytest.raises(ValueError, match="Nenhum passo"):
        resumir_passos([Passo(math.nan, math.nan, False)])


def test_linha_da_epoca_junta_treino_e_validacao() -> None:
    estatisticas = resumir_passos([*FINITOS, Passo(math.nan, 0.5, False)])
    validacao = ValidacaoEpoca(0.45, 0.72, 0.8, 0.66, 40, (0.6, 0.72))
    linha = linha_da_epoca(
        epoca=3,
        passo_global=3 * 1056,
        etas=(9e-4, 9e-5),
        estatisticas=estatisticas,
        validacao=validacao,
        pico_memoria_bytes=6_000_000_000,
        segundos=(400.0, 30.0),
        entrou_candidatos=True,
    )
    assert (linha.epoca, linha.passo) == (3, 3168)
    assert (linha.eta_decoder, linha.eta_encoder) == (9e-4, 9e-5)
    assert linha.perda_total == pytest.approx(0.70)
    assert (linha.dice_validacao, linha.limiar) == (0.72, 0.45)
    assert (linha.precisao_validacao, linha.recall_validacao) == (0.8, 0.66)
    assert linha.passos_nao_finitos == 1
    assert (linha.segundos_treino, linha.segundos_validacao) == (400.0, 30.0)
    assert linha.entrou_candidatos
