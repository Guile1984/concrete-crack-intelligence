"""Testes da parte 2 da sonda em domínio puro (passo 10w, decisão 3).

Puros: rodam na job core. Usam as linhas e a L4 de brinquedo do
``test_sonda`` e os critérios do ``test_sonda_decisao``, com contas
conferidas à mão: épocas de 201 + 100 e 202 + 100 segundos, média 301,5; a
época estimada da L4 de brinquedo é 1.056 × 0,20 + 120 = 331,2.
"""

import dataclasses
import math

import pytest

from concrete_crack.domain.sonda import avaliar_epocas
from test_sonda import linha, medicao_l4
from test_sonda_decisao import CRITERIOS

EPOCA_MEDIDA = (201.0 + 100.0 + 202.0 + 100.0) / 2
EPOCA_ESTIMADA = 1056 * 0.20 + 120.0
PLANO = 10 * (30 * EPOCA_MEDIDA + 1200.0) / 3600 * 2.17


def test_perda_que_cai_e_plano_que_cabe_nada_contraria() -> None:
    a = avaliar_epocas([linha(1, 0.9), linha(2, 0.6)], medicao_l4(), CRITERIOS, 4.0)
    assert not a.divergiu
    assert a.perdas == (0.9, 0.6)
    assert a.passos_nao_finitos == 0
    assert a.segundos_epoca == pytest.approx(EPOCA_MEDIDA)
    assert a.segundos_epoca_estimada == pytest.approx(EPOCA_ESTIMADA)
    assert a.razao_estimada_medida == pytest.approx(EPOCA_ESTIMADA / EPOCA_MEDIDA)
    assert a.segundos_passo == pytest.approx(202.0 / 1056)
    assert a.unidades_plano == pytest.approx(PLANO)
    assert a.unidades_gastas == 4.0
    assert a.unidades_previstas == pytest.approx(PLANO + 4.0)
    assert a.cabe and a.contrariedades == ()


def test_perda_que_nao_cai_contraria_as_regras() -> None:
    a = avaliar_epocas([linha(1, 0.9), linha(2, 0.9)], medicao_l4(), CRITERIOS, 4.0)
    assert a.divergiu
    assert a.contrariedades == (
        "houve passo não finito ou a perda da época 2 não caiu (A80, parte 2)",
    )


def test_passo_nao_finito_contraria_as_regras() -> None:
    linhas = [linha(1, 0.9), linha(2, 0.6, nao_finitos=3)]
    a = avaliar_epocas(linhas, medicao_l4(), CRITERIOS, 4.0)
    assert a.divergiu and a.passos_nao_finitos == 3
    assert "passo não finito" in a.contrariedades[0]


def test_orcamento_estourado_contraria_as_regras() -> None:
    gasto = 160.0 - PLANO + 0.01
    a = avaliar_epocas([linha(1, 0.9), linha(2, 0.6)], medicao_l4(), CRITERIOS, gasto)
    assert not a.cabe
    assert a.contrariedades == ("a previsão passa da margem do teto (A74, A76, A80)",)


def test_orcamento_no_limite_ainda_cabe() -> None:
    gasto = 160.0 - PLANO - 1e-9
    a = avaliar_epocas([linha(1, 0.9), linha(2, 0.6)], medicao_l4(), CRITERIOS, gasto)
    assert a.cabe


def test_divergencia_e_orcamento_entram_os_dois_na_ordem() -> None:
    linhas = [linha(1, 0.9), linha(2, 1.2)]
    a = avaliar_epocas(linhas, medicao_l4(), CRITERIOS, 150.0)
    assert len(a.contrariedades) == 2
    assert "perda" in a.contrariedades[0] and "teto" in a.contrariedades[1]


def test_uma_epoca_so_e_recusada() -> None:
    with pytest.raises(ValueError, match="pelo menos 2 épocas"):
        avaliar_epocas([linha(1, 0.9)], medicao_l4(), CRITERIOS, 4.0)


def test_epocas_sem_tempo_sao_recusadas() -> None:
    linhas = [
        dataclasses.replace(
            linha(epoca, perda), segundos_treino=0.0, segundos_validacao=0.0
        )
        for epoca, perda in ((1, 0.9), (2, 0.6))
    ]
    with pytest.raises(ValueError, match="tempo positivo"):
        avaliar_epocas(linhas, medicao_l4(), CRITERIOS, 4.0)


@pytest.mark.parametrize("gasto", [-0.01, math.nan, math.inf])
def test_gasto_negativo_ou_nao_finito_e_recusado(gasto: float) -> None:
    with pytest.raises(ValueError, match="gasto"):
        avaliar_epocas([linha(1, 0.9), linha(2, 0.6)], medicao_l4(), CRITERIOS, gasto)
