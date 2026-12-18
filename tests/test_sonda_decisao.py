"""Testes da decisão da sonda em domínio puro (passo 10l, decisão 3).

Puros: rodam na job core. Usam a L4 de brinquedo do ``test_sonda`` e uma T4
de brinquedo, com tempos constantes conferidos à mão.
"""

import dataclasses

import pytest

from concrete_crack.domain.sonda import CriteriosSonda, decidir
from test_sonda import GB, corrida, medicao_l4

CRITERIOS = CriteriosSonda(
    passos_por_epoca=1056,
    n_epocas=30,
    treinos=10,
    ganho_minimo=1.10,
    fracao_maxima_memoria=0.90,
    fracao_maxima_leitura=0.20,
    gpu_preferida="L4",
    diferenca_empate=0.10,
    teto_unidades=200.0,
    fracao_margem=0.80,
    precisao_por_gpu={"L4": "bfloat16", "T4": "float16"},
    modo_deterministico=True,
)


def medicao_t4(**trocas):
    corridas = {
        "R1": corrida(0.02, 0.48, precisao="float16"),
        "R2": corrida(0.02, 0.48, precisao="float16"),
        "R3": corrida(0.02, 0.48, precisao="float16"),
        "R4": corrida(0.02, 0.46, precisao="float16", deterministico=False),
        "R5": corrida(0.02, 1.20, precisao="float32", hash_pesos="c" * 64),
    }
    corridas.update(trocas)
    return dataclasses.replace(
        medicao_l4(),
        gpu="T4",
        memoria_total_bytes=15 * GB,
        taxa_unidades_hora=1.80,
        segundos_tiles=1500.0,
        segundos_validacao=200.0,
        corridas=corridas,
    )


def test_l4_mais_barata_vence_e_nada_contraria() -> None:
    decisao = decidir([medicao_t4(), medicao_l4()], CRITERIOS, 4.0)
    assert decisao.gpu == "L4"
    assert decisao.avaliacoes["L4"].unidades_plano == pytest.approx(
        10 * (30 * 331.2 + 1200) / 3600 * 2.17
    )
    assert decisao.unidades_previstas == pytest.approx(
        decisao.avaliacoes["L4"].unidades_plano + 4.0
    )
    assert decisao.cabe and decisao.contrariedades == ()


def test_modo_que_nao_reproduz_contraria_as_regras() -> None:
    l4 = medicao_l4(R2=corrida(0.02, 0.18, hash_pesos="d" * 64))
    decisao = decidir([medicao_t4(), l4], CRITERIOS, 4.0)
    assert decisao.contrariedades == (
        "o modo determinístico não reproduziu os pesos (A76)",
    )


def test_precisao_que_volta_ao_float32_contraria_as_regras() -> None:
    r5 = corrida(0.02, 0.19, precisao="float32", hash_pesos="c" * 64)
    decisao = decidir([medicao_t4(), medicao_l4(R5=r5)], CRITERIOS, 4.0)
    assert decisao.gpu == "L4"
    assert "a precisão que fica é float32" in decisao.contrariedades[0]


def test_memoria_estourada_contraria_as_regras() -> None:
    r1 = corrida(0.02, 0.18, pico=23 * GB)
    decisao = decidir([medicao_t4(), medicao_l4(R1=r1)], CRITERIOS, 4.0)
    assert any("memória" in item for item in decisao.contrariedades)


def test_gasto_que_estoura_a_margem_contraria_as_regras() -> None:
    decisao = decidir([medicao_t4(), medicao_l4()], CRITERIOS, 100.0)
    assert not decisao.cabe
    assert any("margem do teto" in item for item in decisao.contrariedades)


def test_so_a_gpu_escolhida_e_conferida() -> None:
    t4 = medicao_t4(R2=corrida(0.02, 0.48, precisao="float16", hash_pesos="e" * 64))
    decisao = decidir([t4, medicao_l4()], CRITERIOS, 4.0)
    assert decisao.gpu == "L4" and decisao.contrariedades == ()
    assert not decisao.avaliacoes["T4"].deterministico


@pytest.mark.parametrize(
    ("medicoes", "gasto", "trecho"),
    [
        ([], 0.0, "uma medição por GPU"),
        ([medicao_l4(), medicao_l4()], 0.0, "uma medição por GPU"),
        ([medicao_l4()], -1.0, "gasto"),
        ([medicao_l4()], float("nan"), "gasto"),
    ],
)
def test_entradas_invalidas_sao_recusadas(medicoes, gasto, trecho) -> None:
    with pytest.raises(ValueError, match=trecho):
        decidir(medicoes, CRITERIOS, gasto)
