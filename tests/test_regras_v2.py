"""Trava da versão 2 das regras (passo 15g; A105)."""

import dataclasses

import pytest

from concrete_crack.config.regras import (
    EQUIVALENTE_NO_S1,
    NAO_MUDAM_O_TREINO,
    NAO_SE_APLICA,
    REGRAS,
    REGRAS_V1,
    REGRAS_V2,
    VERSOES_REGRAS,
)
from concrete_crack.domain.identidade_execucao import hash_das_regras

HASH_V2 = "fccf6862437c319d29682907e65ba70d77b6a553cf1053a3027ec8417db159f9"


def novos() -> dict[str, object]:
    antigos = {campo.name for campo in dataclasses.fields(REGRAS_V1)}
    todos = dataclasses.asdict(REGRAS_V2)
    return {nome: valor for nome, valor in todos.items() if nome not in antigos}


def test_versao_2_esta_congelada_e_e_a_atual() -> None:
    assert hash_das_regras(dataclasses.asdict(REGRAS_V2)) == HASH_V2
    assert VERSOES_REGRAS[:2] == (REGRAS_V1, REGRAS_V2)
    assert REGRAS is REGRAS_V2


def test_valores_pre_registrados_na_4a() -> None:
    assert novos() == {
        "limiares_rede": (*REGRAS_V1.limiares_frangi, 0.975, 0.99),
        "tamanhos_minimos_rede": (0, 100, 1000),
        "regra_mascara_reduzida": "maioria",
        "ganho_minimo_cldice": 0.005,
        "perda_maxima_dice": 0.005,
        "tolerancia_f1": 2,
        "minimo_pixels_tile": 100,
        "escalas_treino": (1, 2),
    }


def test_todo_campo_novo_declara_a_que_equivalia_no_s1() -> None:
    atuais = {campo.name for campo in dataclasses.fields(REGRAS)}
    depois_da_v1 = atuais - {campo.name for campo in dataclasses.fields(REGRAS_V1)}
    assert set(EQUIVALENTE_NO_S1) == depois_da_v1
    assert set(NAO_MUDAM_O_TREINO) <= depois_da_v1
    assert all(motivo.strip() for motivo in NAO_MUDAM_O_TREINO.values())


def test_equivalentes_sao_os_valores_com_que_o_s1_rodou() -> None:
    aplicaveis = {n: v for n, v in EQUIVALENTE_NO_S1.items() if v != NAO_SE_APLICA}
    assert aplicaveis == {
        "limiares_rede": REGRAS_V1.limiares_frangi,
        "tamanhos_minimos_rede": (REGRAS_V1.tamanho_minimo_selecao_s1,),
        "escalas_treino": (1,),
    }


@pytest.mark.parametrize(
    ("campo", "valor", "trecho"),
    [
        ("limiares_rede", (0.5, 0.4), "crescentes"),
        ("limiares_rede", (0.0, 0.5), "crescentes"),
        ("limiares_rede", (*REGRAS_V1.limiares_frangi, 1.0), "crescentes"),
        ("limiares_rede", (0.5, 0.975), "conter a da escolha"),
        ("tamanhos_minimos_rede", (100, 1000), "a partir de 0"),
        ("tamanhos_minimos_rede", (0, 1000, 100), "a partir de 0"),
        ("regra_mascara_reduzida", "suave", "maioria ou qualquer"),
        ("ganho_minimo_cldice", 0.0, "ganho mínimo"),
        ("perda_maxima_dice", -0.005, "perda máxima"),
        ("tolerancia_f1", 0, "pelo menos 1 px"),
        ("minimo_pixels_tile", 0, "caber num tile"),
        ("minimo_pixels_tile", 512 * 512 + 1, "caber num tile"),
        ("escalas_treino", (1, 4), "nativa e a reduzida"),
        ("peso_dice", -1.0, "[Pp]eso"),
    ],
)
def test_valores_incoerentes_sao_recusados(
    campo: str, valor: object, trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        dataclasses.replace(REGRAS_V2, **{campo: valor})
