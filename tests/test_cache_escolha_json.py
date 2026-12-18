"""Testes do cache em JSON da escolha final (passo 11a, decisão 2).

Sem torch: rodam na job core. Ida e volta das contagens, recusa de arquivo
feito com outra chave ou outro candidato, nome seguro para as fotos do split
(``rgb/001.jpg``) e gravação sem sobra do arquivo provisório.
"""

from pathlib import Path

import pytest

from concrete_crack.domain.agregacao import ImagemAvaliada
from concrete_crack.domain.metricas import Contagens, ContagensEsqueleto
from concrete_crack.infrastructure.cache_escolha_json import (
    CacheEscolhaJson,
    nome_do_arquivo,
)

CHAVE = {"limiares": (0.25, 0.5), "sobreposicao": 0.5, "metodo": "zhang"}
SHAS = {4: "a" * 64, 2: "b" * 64}
AVALIADAS = (
    ImagemAvaliada(
        "rgb/001.jpg", Contagens(7, 7, 0, 67), ContagensEsqueleto(7, 14, 7, 7)
    ),
    ImagemAvaliada(
        "rgb/001.jpg", Contagens(7, 0, 0, 74), ContagensEsqueleto(7, 7, 7, 7)
    ),
)


def cache(pasta: Path, chave=CHAVE, shas=SHAS) -> CacheEscolhaJson:
    return CacheEscolhaJson(pasta, chave, shas)


def test_ida_e_volta(tmp_path: Path) -> None:
    cache(tmp_path).gravar(4, "rgb/001.jpg", AVALIADAS)
    assert cache(tmp_path).ler(4, "rgb/001.jpg") == AVALIADAS


def test_foto_ainda_nao_feita_devolve_none(tmp_path: Path) -> None:
    assert cache(tmp_path).ler(4, "rgb/001.jpg") is None


def test_arquivo_fica_na_pasta_da_epoca_sem_sobra(tmp_path: Path) -> None:
    cache(tmp_path).gravar(4, "rgb/001.jpg", AVALIADAS)
    assert [p.name for p in (tmp_path / "e04").iterdir()] == ["rgb__001.jpg.json"]


def test_outra_chave_e_recusada(tmp_path: Path) -> None:
    cache(tmp_path).gravar(4, "rgb/001.jpg", AVALIADAS)
    outra = {**CHAVE, "sobreposicao": 0.0}
    with pytest.raises(ValueError, match="outros chave"):
        cache(tmp_path, chave=outra).ler(4, "rgb/001.jpg")


def test_outro_candidato_e_recusado(tmp_path: Path) -> None:
    cache(tmp_path).gravar(4, "rgb/001.jpg", AVALIADAS)
    with pytest.raises(ValueError, match="sha256_candidato"):
        cache(tmp_path, shas={4: "c" * 64}).ler(4, "rgb/001.jpg")


def test_avaliacoes_de_outra_foto_sao_recusadas(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rgb/002.jpg"):
        cache(tmp_path).gravar(4, "rgb/002.jpg", AVALIADAS)


def test_epoca_sem_hash_e_recusada(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="época 9"):
        cache(tmp_path).gravar(9, "rgb/001.jpg", AVALIADAS)


def test_nome_do_arquivo() -> None:
    assert nome_do_arquivo("rgb/001.jpg") == "rgb__001.jpg.json"


@pytest.mark.parametrize(
    "foto", ["../001.jpg", "rgb/../x.jpg", "a__b.jpg", "rgb\\001.jpg"]
)
def test_nome_inesperado_e_recusado(foto: str) -> None:
    with pytest.raises(ValueError, match="inesperado"):
        nome_do_arquivo(foto)
