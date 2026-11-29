"""Testes da gravação e da leitura do registro dos pesos da U-Net (sem torch)."""

import json
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_manifesto_pesos_unet
from concrete_crack.domain.pesos_url import RegistroPesosUrl
from concrete_crack.infrastructure.registro_pesos_url_json import (
    carregar_registro_pesos_url,
    gravar_registro_pesos_url,
)

REGISTRO = RegistroPesosUrl(
    url="https://download.pytorch.org/models/resnet18-f37072fd.pth",
    arquivo="resnet18-f37072fd.pth",
    tamanho_bytes=123_456,
    sha256="f37072fd" + "0" * 56,
    data_download="2026-11-29",
)


def test_manifesto_fica_em_manifests_ao_lado_do_dos_embeddings(tmp_path: Path) -> None:
    assert caminho_manifesto_pesos_unet(tmp_path) == (
        tmp_path / "manifests" / "pesos_unet.json"
    )


def test_gravar_e_carregar_devolve_o_mesmo_registro(tmp_path: Path) -> None:
    destino = caminho_manifesto_pesos_unet(tmp_path)
    gravar_registro_pesos_url(REGISTRO, destino)
    assert carregar_registro_pesos_url(destino) == REGISTRO


def test_gravacao_e_deterministica_com_lf_e_quebra_final(tmp_path: Path) -> None:
    destino = tmp_path / "pesos.json"
    gravar_registro_pesos_url(REGISTRO, destino)
    bruto = destino.read_bytes()
    assert b"\r\n" not in bruto
    assert bruto.endswith(b"}\n")
    assert list(json.loads(bruto)) == [
        "url",
        "arquivo",
        "tamanho_bytes",
        "sha256",
        "data_download",
    ]


@pytest.mark.parametrize("mudanca", ["falta", "sobra"])
def test_campo_faltando_ou_sobrando_e_recusado(tmp_path: Path, mudanca: str) -> None:
    destino = tmp_path / "pesos.json"
    gravar_registro_pesos_url(REGISTRO, destino)
    conteudo = json.loads(destino.read_text(encoding="utf-8"))
    if mudanca == "falta":
        del conteudo["sha256"]
    else:
        conteudo["licenca"] = "bsd-3-clause"
    destino.write_text(json.dumps(conteudo), encoding="utf-8")
    with pytest.raises(ValueError, match="Campos do registro"):
        carregar_registro_pesos_url(destino)


def test_hash_editado_a_mao_e_recusado_na_leitura(tmp_path: Path) -> None:
    destino = tmp_path / "pesos.json"
    gravar_registro_pesos_url(REGISTRO, destino)
    conteudo = json.loads(destino.read_text(encoding="utf-8"))
    conteudo["sha256"] = "0" * 64
    destino.write_text(json.dumps(conteudo), encoding="utf-8")
    with pytest.raises(ValueError, match="prefixo publicado"):
        carregar_registro_pesos_url(destino)
