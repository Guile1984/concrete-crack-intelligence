"""Trava das regras da sonda e do orçamento (A80): mudar um valor exige editá-la.

Fica num arquivo próprio, e não em ``test_regras_pre_registradas.py``, para que
cada pré-registro novo traga um arquivo de trava pequeno e completo.
"""

import math
from dataclasses import replace

import pytest

from concrete_crack.config.regras import REGRAS


def test_corridas_de_5_mais_50_passos_com_retomada_no_25() -> None:
    assert REGRAS.passos_aquecimento_sonda == 5
    assert REGRAS.passos_sonda == 50
    assert REGRAS.passo_retomada_sonda == 25


def test_limites_de_precisao_memoria_e_leitura() -> None:
    assert REGRAS.ganho_minimo_precisao == 1.10
    assert REGRAS.fracao_maxima_memoria == 0.90
    assert REGRAS.fracao_maxima_leitura == 0.20


def test_empate_de_10_por_cento_vence_a_l4() -> None:
    assert REGRAS.diferenca_empate_gpu == 0.10
    assert REGRAS.gpu_preferida == "L4"


def test_teto_de_200_unidades_com_previsao_ate_160() -> None:
    assert REGRAS.preco_100_unidades_usd == 9.99
    assert REGRAS.teto_unidades == 200.0
    assert math.floor(20.0 / 9.99 * 100) == 200
    assert REGRAS.fracao_margem_orcamento == 0.80
    assert REGRAS.teto_unidades * REGRAS.fracao_margem_orcamento == 160.0


def test_dez_treinos_previstos_e_duas_epocas_reais_na_sonda() -> None:
    assert REGRAS.treinos_previstos == 10
    assert REGRAS.epocas_sonda == 2


@pytest.mark.parametrize(
    ("mudancas", "trecho"),
    [
        ({"passos_aquecimento_sonda": 0}, "aquecimento"),
        ({"passos_sonda": 1}, "aquecimento"),
        ({"passo_retomada_sonda": 0}, "retomada"),
        ({"passo_retomada_sonda": 55}, "retomada"),
        ({"ganho_minimo_precisao": 1.0}, "ganho mínimo"),
        ({"fracao_maxima_memoria": 0.0}, "memória"),
        ({"fracao_maxima_memoria": 1.1}, "memória"),
        ({"fracao_maxima_leitura": 1.0}, "leitura"),
        ({"diferenca_empate_gpu": 1.0}, "empate"),
        ({"gpu_preferida": "A100"}, "GPU preferida"),
        ({"preco_100_unidades_usd": 0.0}, "preço"),
        ({"teto_unidades": 201.0}, "deve ser 200"),
        ({"fracao_margem_orcamento": 0.0}, "margem"),
        ({"treinos_previstos": 8}, "pelo menos 9"),
        ({"epocas_sonda": 0}, "épocas da sonda"),
        ({"epocas_sonda": 30}, "épocas da sonda"),
    ],
)
def test_sonda_invalida_e_recusada(mudancas: dict[str, object], trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        replace(REGRAS, **mudancas)
