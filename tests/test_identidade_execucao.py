"""Testes da identidade de uma execução de treino (A77, item 1).

Funções puras: rodam na job core, sem torch. O hash das regras é calculado
sobre todos os campos de ``REGRAS``, montados por ``dataclasses.asdict``.
"""

import dataclasses
import math

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.identidade_execucao import (
    IdentidadeExecucao,
    conferir_retomada,
    hash_das_regras,
    texto_canonico,
)

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
REGRAS_A = "c" * 64
REGRAS_B = "d" * 64


def campos() -> dict:
    return dataclasses.asdict(REGRAS)


def test_texto_canonico_ordena_as_chaves_e_tira_os_espacos() -> None:
    assert texto_canonico({"b": 1, "a": (0.5, "ç")}) == '{"a":[0.5,"ç"],"b":1}'


def test_ordem_dos_campos_nao_muda_o_hash() -> None:
    original = campos()
    invertido = dict(reversed(list(original.items())))
    assert list(invertido) != list(original)
    assert hash_das_regras(invertido) == hash_das_regras(original)


def test_hash_das_regras_tem_64_hexadecimais_e_se_repete() -> None:
    primeiro = hash_das_regras(campos())
    assert len(primeiro) == 64
    assert set(primeiro) <= set("0123456789abcdef")
    assert hash_das_regras(campos()) == primeiro


def test_mudar_qualquer_campo_muda_o_hash() -> None:
    original = campos()
    referencia = hash_das_regras(original)
    for nome in original:
        alterado = dict(original)
        alterado[nome] = "alterado"
        assert hash_das_regras(alterado) != referencia, nome


def test_um_valor_de_regra_alterado_muda_o_hash() -> None:
    alterado = dataclasses.replace(REGRAS, n_epocas=REGRAS.n_epocas + 1)
    assert hash_das_regras(dataclasses.asdict(alterado)) != hash_das_regras(campos())


@pytest.mark.parametrize("valor", [math.nan, math.inf])
def test_nan_e_infinito_sao_recusados(valor: float) -> None:
    with pytest.raises(ValueError):
        hash_das_regras({"x": valor})


def test_retomada_com_a_mesma_identidade_passa() -> None:
    conferir_retomada(
        IdentidadeExecucao(COMMIT_A, REGRAS_A), IdentidadeExecucao(COMMIT_A, REGRAS_A)
    )


def test_retomada_com_outro_commit_e_recusada() -> None:
    with pytest.raises(ValueError, match="commit gravado é aaaaaaaaaaaa") as erro:
        conferir_retomada(
            IdentidadeExecucao(COMMIT_A, REGRAS_A),
            IdentidadeExecucao(COMMIT_B, REGRAS_A),
        )
    assert "hash das regras" not in str(erro.value)


def test_retomada_com_outras_regras_e_recusada() -> None:
    with pytest.raises(ValueError, match="regras gravado é cccccccccccc"):
        conferir_retomada(
            IdentidadeExecucao(COMMIT_A, REGRAS_A),
            IdentidadeExecucao(COMMIT_A, REGRAS_B),
        )


def test_retomada_com_as_duas_diferencas_cita_as_duas() -> None:
    with pytest.raises(ValueError, match="commit gravado.*regras gravado"):
        conferir_retomada(
            IdentidadeExecucao(COMMIT_A, REGRAS_A),
            IdentidadeExecucao(COMMIT_B, REGRAS_B),
        )


@pytest.mark.parametrize(
    ("commit", "regras", "trecho"),
    [
        ("a" * 39, REGRAS_A, "commit"),
        ("A" * 40, REGRAS_A, "commit"),
        (COMMIT_A, "c" * 63, "regras"),
        (COMMIT_A, "g" * 64, "regras"),
    ],
)
def test_hash_em_formato_invalido_e_recusado(commit, regras, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        IdentidadeExecucao(commit, regras)
