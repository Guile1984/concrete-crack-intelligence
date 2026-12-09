"""Testes das sementes por coordenada (A76), sem torch e sem disco."""

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.sementes import (
    gerador_por_coordenada,
    semente_inteira,
    tupla_da_semente,
)

PROPOSITOS = dict(REGRAS.propositos_semente)


def primeiros(gerador: np.random.Generator) -> tuple[int, ...]:
    """Os 5 primeiros sorteios de 0 a 999, para comparar geradores."""
    return tuple(gerador.integers(0, 1000, 5).tolist())


def test_o_numpy_completa_a_semente_com_zeros() -> None:
    """A colisão que motivou a A76: um zero no fim não muda o gerador."""
    base = primeiros(np.random.default_rng(5))
    assert primeiros(np.random.default_rng((5, 0))) == base
    assert primeiros(np.random.default_rng((5, 0, 0))) == base


def test_o_proposito_vai_no_fim_da_tupla() -> None:
    assert tupla_da_semente(20261205, 2, 5, 37, 3) == (20261205, 5, 37, 3, 2)


def test_mesmas_coordenadas_dao_os_mesmos_sorteios() -> None:
    assert primeiros(gerador_por_coordenada(5, 1, 0)) == primeiros(
        gerador_por_coordenada(5, 1, 0)
    )


def test_coordenadas_com_zero_nao_colidem() -> None:
    sorteios = {
        primeiros(gerador_por_coordenada(5, 1)),
        primeiros(gerador_por_coordenada(5, 1, 0)),
        primeiros(gerador_por_coordenada(5, 1, 0, 0)),
        primeiros(np.random.default_rng(5)),
    }
    assert len(sorteios) == 4


def test_cada_proposito_tem_o_seu_gerador() -> None:
    sorteios = {
        primeiros(gerador_por_coordenada(5, codigo, 3))
        for codigo in PROPOSITOS.values()
    }
    assert len(sorteios) == len(PROPOSITOS)


def test_semente_inteira_e_estavel_e_cabe_em_32_bits() -> None:
    codigo = PROPOSITOS["pesos_iniciais"]
    valor = semente_inteira(20261205, codigo)
    assert valor == semente_inteira(20261205, codigo)
    assert 0 <= valor < 2**32
    assert valor != semente_inteira(20261206, codigo)


def test_sementes_dos_pesos_iniciais_das_3_seeds_de_treino() -> None:
    """Valores conhecidos: uma mudança no NumPy que os altere quebra este teste."""
    codigo = PROPOSITOS["pesos_iniciais"]
    valores = [semente_inteira(seed, codigo) for seed in REGRAS.seeds_treino]
    assert valores == [3892731172, 2391806111, 741819868]


@pytest.mark.parametrize(
    ("seed", "proposito", "coordenadas", "trecho"),
    [
        (0, 1, (), "semente"),
        (2**32, 1, (), "semente"),
        (5, 0, (), "propósito"),
        (5, 1, (3, -1), "coordenadas"),
    ],
)
def test_entradas_invalidas_sao_recusadas(
    seed: int, proposito: int, coordenadas: tuple[int, ...], trecho: str
) -> None:
    with pytest.raises(ValueError, match=trecho):
        tupla_da_semente(seed, proposito, *coordenadas)
