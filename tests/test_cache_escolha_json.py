"""Testes do cache em JSON da escolha final (passo 11a, decisão 2).

Sem torch: rodam na job core. Ida e volta das contagens, recusa de arquivo
feito com outra chave ou outro candidato, nome seguro para as fotos do split
(``rgb/001.jpg``) e gravação sem sobra do arquivo provisório. Do passo 14c
(A95): os itens obrigatórios do formato 2, a mensagem que diz o que mudou e a
leitura de um cache como os do S1, no formato 1. ``CACHE_DO_S1`` é o começo
do arquivo real da ``rgb/001.jpg`` do candidato e25 da seed 20261205, com os
dois primeiros limiares.
"""

import json
from pathlib import Path

import pytest

from concrete_crack.domain.agregacao import ImagemAvaliada
from concrete_crack.domain.metricas import Contagens, ContagensEsqueleto
from concrete_crack.infrastructure.cache_escolha_json import (
    FORMATO_S1,
    CacheEscolhaJson,
    nome_do_arquivo,
)
from concrete_crack.presentation.treino import chave_do_cache_s1

CHAVE_S1 = {"limiares": (0.25, 0.5), "sobreposicao": 0.5, "metodo": "zhang"}
CHAVE = {
    **CHAVE_S1,
    "hash_regras": "d" * 64,
    "sha256_manifesto_pixels": "e" * 64,
    "arvore_src": "a" * 40,
    "versoes": {"python": "3.12.13", "torch": "2.13.0"},
    "escala": 1,
}
CACHE_DO_S1 = (
    '{"formato": 1, "chave": {"limiares": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, '
    '0.65, 0.75, 0.85, 0.95], "sobreposicao": 0.5, "metodo_esqueleto": "zhang", '
    '"lado": 512, "precisao": "float32"}, "sha256_candidato": '
    '"0e1edd26468159c1401a027d26a916413f38c3dee99b8a1af73b13415fbec9b3", '
    '"epoca": 25, "foto": "rgb/001.jpg", "limiares": [{"pixels": [63210, 18310, '
    '12511, 7896241], "esqueletos": [4859, 4995, 4722, 5080]}, {"pixels": [62279, '
    '16813, 13442, 7897738], "esqueletos": [4831, 4947, 4688, 5080]}]}'
)
SHAS = {4: "a" * 64, 2: "b" * 64}
AVALIADAS = (
    ImagemAvaliada(
        "rgb/001.jpg", Contagens(7, 7, 0, 67), ContagensEsqueleto(7, 14, 7, 7)
    ),
    ImagemAvaliada(
        "rgb/001.jpg", Contagens(7, 0, 0, 74), ContagensEsqueleto(7, 7, 7, 7)
    ),
)


def cache(pasta: Path, chave=CHAVE, shas=SHAS, **outros) -> CacheEscolhaJson:
    return CacheEscolhaJson(pasta, chave, shas, **outros)


def test_ida_e_volta(tmp_path: Path) -> None:
    cache(tmp_path).gravar(4, "rgb/001.jpg", AVALIADAS)
    assert cache(tmp_path).ler(4, "rgb/001.jpg") == AVALIADAS


def test_foto_ainda_nao_feita_devolve_none(tmp_path: Path) -> None:
    assert cache(tmp_path).ler(4, "rgb/001.jpg") is None


def test_arquivo_fica_na_pasta_da_epoca_sem_sobra(tmp_path: Path) -> None:
    cache(tmp_path).gravar(4, "rgb/001.jpg", AVALIADAS)
    assert [p.name for p in (tmp_path / "e04").iterdir()] == ["rgb__001.jpg.json"]


@pytest.mark.parametrize(
    ("mudanca", "trecho"),
    [
        ({"sobreposicao": 0.0}, r"chave.sobreposicao (gravado 0.5, agora 0.0)"),
        ({"escala": 2}, "chave.escala (gravado 1, agora 2)"),
        ({"hash_regras": "f" * 64}, f"chave.hash_regras (gravado {'d' * 64}, agora"),
        (
            {"sha256_manifesto_pixels": "f" * 64},
            f"chave.sha256_manifesto_pixels (gravado {'e' * 64}, agora",
        ),
        ({"arvore_src": "b" * 40}, f"chave.arvore_src (gravado {'a' * 40}, agora"),
        (
            {"versoes": {"python": "3.12.13", "torch": "2.14.0"}},
            "chave.versoes.torch (gravado 2.13.0, agora 2.14.0)",
        ),
        (
            {"versoes": {"python": "3.12.13"}},
            "chave.versoes.torch (gravado 2.13.0, agora ausente)",
        ),
        (
            {"versoes": {**CHAVE["versoes"], "numpy": "2.5.3"}},
            "chave.versoes.numpy (gravado ausente, agora 2.5.3)",
        ),
    ],
)
def test_outra_chave_e_recusada_dizendo_so_o_que_mudou(
    tmp_path: Path, mudanca: dict, trecho: str
) -> None:
    cache(tmp_path).gravar(4, "rgb/001.jpg", AVALIADAS)
    antes = cache(tmp_path).caminho(4, "rgb/001.jpg").read_bytes()
    with pytest.raises(ValueError) as erro:
        cache(tmp_path, chave={**CHAVE, **mudanca}).ler(4, "rgb/001.jpg")
    assert trecho in str(erro.value)
    assert str(erro.value).count("(gravado ") == 1
    assert cache(tmp_path).caminho(4, "rgb/001.jpg").read_bytes() == antes


def test_varias_mudancas_aparecem_todas(tmp_path: Path) -> None:
    cache(tmp_path).gravar(4, "rgb/001.jpg", AVALIADAS)
    outra = {**CHAVE, "sobreposicao": 0.0, "metodo": "lee"}
    with pytest.raises(ValueError, match=r"sobreposicao .*; chave.metodo .*lee\)"):
        cache(tmp_path, chave=outra).ler(4, "rgb/001.jpg")


@pytest.mark.parametrize(
    "nome",
    ["hash_regras", "sha256_manifesto_pixels", "arvore_src", "versoes", "escala"],
)
def test_formato_2_exige_os_itens_novos(tmp_path: Path, nome: str) -> None:
    sem = {k: v for k, v in CHAVE.items() if k != nome}
    with pytest.raises(ValueError, match=f"Falta na chave do cache: {nome} "):
        cache(tmp_path, chave=sem)
    with pytest.raises(ValueError, match=f"Falta na chave do cache: {nome} "):
        cache(tmp_path, chave={**CHAVE, nome: type(CHAVE[nome])()})


def test_formato_1_recusa_os_itens_que_o_s1_nao_guardou(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="S1 não guardaram hash_regras, sha256"):
        cache(tmp_path, formato=FORMATO_S1)


def test_formato_que_nao_existe_e_recusado(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="não tem o formato 3"):
        cache(tmp_path, formato=3)


def test_um_formato_nao_le_o_outro(tmp_path: Path) -> None:
    do_s1 = cache(tmp_path, chave=CHAVE_S1, formato=FORMATO_S1)
    do_s1.gravar(4, "rgb/001.jpg", AVALIADAS)
    assert do_s1.ler(4, "rgb/001.jpg") == AVALIADAS
    with pytest.raises(ValueError, match="está no formato 1, e esta medida usa o 2"):
        cache(tmp_path).ler(4, "rgb/001.jpg")
    cache(tmp_path).gravar(2, "rgb/001.jpg", AVALIADAS)
    with pytest.raises(ValueError, match="está no formato 2, e esta medida usa o 1"):
        do_s1.ler(2, "rgb/001.jpg")


def test_cache_real_do_s1_continua_legivel(tmp_path: Path) -> None:
    shas = {25: json.loads(CACHE_DO_S1)["sha256_candidato"]}
    do_s1 = CacheEscolhaJson(tmp_path, chave_do_cache_s1(), shas, FORMATO_S1)
    caminho = do_s1.caminho(25, "rgb/001.jpg")
    caminho.parent.mkdir()
    caminho.write_text(CACHE_DO_S1, encoding="utf-8")
    primeira, segunda = do_s1.ler(25, "rgb/001.jpg")
    assert primeira.pixels == Contagens(63210, 18310, 12511, 7896241)
    assert segunda.esqueletos == ContagensEsqueleto(4831, 4947, 4688, 5080)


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
