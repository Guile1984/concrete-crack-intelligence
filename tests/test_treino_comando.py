"""Testes do comando do treino: o subcomando planejar (A79, item 1).

Sem torch e sem imagens: rodam na job core. Cada teste monta uma raiz
temporária com cópias dos três manifestos reais que o plano lê (a ficha de
procedência, o manifesto de arquivos do CCSD e o split).
"""

import dataclasses
import shutil
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import (
    caminho_fontes,
    caminho_manifesto_arquivos,
    caminho_split,
)
from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.identidade_execucao import hash_das_regras
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.infrastructure.registro_execucao_json import ler_registro
from concrete_crack.presentation.treino import (
    caminho_registro_execucao,
    main,
    planejar,
)

RAIZ_REAL = Path(__file__).resolve().parents[1]
ID = "s1_unet_base_seed20261205"


def montar_raiz(tmp_path: Path) -> Path:
    raiz = tmp_path / "projeto"
    for caminho in (
        caminho_fontes,
        lambda r: caminho_manifesto_arquivos(r, "ccsd"),
        caminho_split,
    ):
        destino = caminho(raiz)
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(caminho(RAIZ_REAL), destino)
    return raiz


def planejar_padrao(raiz: Path, seed: int = REGRAS.seeds_treino[0]):
    return planejar(
        raiz,
        ID,
        seed,
        "A U-Net supera o Frangi na validação.",
        "nenhuma (execução base)",
        "frangi_ajuste_v1",
    )


def test_grava_o_plano_com_as_regras_e_os_manifestos(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    lido = ler_registro(caminho_registro_execucao(raiz, ID))
    plano = lido.plano
    assert lido.andamento.status == rx.PLANEJADO
    assert lido.ambiente is None and not lido.andamento.epocas
    assert (plano.experiment_id, plano.seed, plano.fonte_id) == (
        ID,
        20261205,
        "ccsd",
    )
    assert plano.versao_dataset == "v1"
    assert plano.sha256_manifesto == sha256_do_arquivo(
        caminho_manifesto_arquivos(raiz, "ccsd")
    )
    assert plano.sha256_split == sha256_do_arquivo(caminho_split(raiz))


def test_hash_do_plano_e_o_da_identidade_do_last(tmp_path: Path) -> None:
    """Com tuplas (como o last calcula) ou com listas (como o JSON guarda)."""
    raiz = montar_raiz(tmp_path)
    plano = planejar_padrao(raiz).plano
    assert plano.hash_regras == hash_das_regras(dataclasses.asdict(REGRAS))
    assert set(plano.regras) == {campo.name for campo in dataclasses.fields(REGRAS)}


def test_seed_fora_das_pre_registradas_e_recusada(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    with pytest.raises(ValueError, match="seeds_treino"):
        planejar_padrao(raiz, seed=12345)
    assert not caminho_registro_execucao(raiz, ID).exists()


def test_registro_existente_nao_e_sobrescrito(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    destino = caminho_registro_execucao(raiz, ID)
    antes = destino.read_bytes()
    with pytest.raises(FileExistsError, match="não se reescreve"):
        planejar_padrao(raiz, seed=REGRAS.seeds_treino[1])
    assert destino.read_bytes() == antes


def test_split_de_outro_manifesto_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    with caminho_manifesto_arquivos(raiz, "ccsd").open("ab") as saida:
        saida.write(b"\n")
    with pytest.raises(ValueError, match="manifesto de arquivos atual"):
        planejar_padrao(raiz)


def test_identificador_invalido_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    with pytest.raises(ValueError, match="experiment_id"):
        planejar(raiz, "S1 com espaço", REGRAS.seeds_treino[0], "h", "v", "r")


def test_main_grava_e_depois_recusa_repetir(tmp_path: Path, capsys) -> None:
    raiz = montar_raiz(tmp_path)
    argv = [
        "--raiz",
        str(raiz),
        "planejar",
        ID,
        "--seed",
        "20261206",
        "--hipotese",
        "h",
        "--variavel",
        "v",
        "--referencia",
        "r",
    ]
    assert main(argv) == 0
    assert "commit e o push" in capsys.readouterr().out
    assert ler_registro(caminho_registro_execucao(raiz, ID)).plano.seed == 20261206
    assert main(argv) == 2
    assert "já existe" in capsys.readouterr().err
