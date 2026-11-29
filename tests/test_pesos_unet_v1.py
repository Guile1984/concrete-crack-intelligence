"""Trava do manifesto real dos pesos do encoder da U-Net (A69), em todo CI.

O download é feito uma única vez; estes testes leem o manifesto versionado em
``manifests/``, sem o arquivo de pesos, e falham se alguém o editar ou se ele
deixar de ser o dos pesos pré-registrados. A conferência do arquivo real, que
fica fora do Git, roda só localmente (marcador data).
"""

from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_manifesto_pesos_unet
from concrete_crack.domain.pesos_url import RegistroPesosUrl
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.infrastructure.registro_pesos_url_json import (
    carregar_registro_pesos_url,
)

RAIZ = Path(__file__).resolve().parents[1]
SHA_MANIFESTO = "86b8be7614aa1e57b0a7fee385a8c58f4f9ca5814964f054f38dc83fef33e4ee"


@pytest.fixture(scope="module")
def registro() -> RegistroPesosUrl:
    """O manifesto versionado dos pesos."""
    return carregar_registro_pesos_url(caminho_manifesto_pesos_unet(RAIZ))


def test_hash_do_manifesto_e_o_do_download(registro: RegistroPesosUrl) -> None:
    assert sha256_do_arquivo(caminho_manifesto_pesos_unet(RAIZ)) == SHA_MANIFESTO


def test_manifesto_e_o_dos_pesos_imagenet1k_v1(registro: RegistroPesosUrl) -> None:
    assert registro == RegistroPesosUrl(
        url="https://download.pytorch.org/models/resnet18-f37072fd.pth",
        arquivo="resnet18-f37072fd.pth",
        tamanho_bytes=46_830_571,
        sha256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        data_download="2026-11-29",
    )


@pytest.mark.torch
def test_url_do_manifesto_e_a_do_torchvision(registro: RegistroPesosUrl) -> None:
    from concrete_crack.config.regras import REGRAS
    from concrete_crack.infrastructure.pesos_torchvision import url_pesos_resnet18

    assert registro.url == url_pesos_resnet18(REGRAS.pesos_encoder_unet)


@pytest.mark.data
def test_arquivo_real_confere_e_entrega_120_chaves_ao_encoder() -> None:
    from concrete_crack.presentation.pesos_unet import conferir_pesos_unet

    assert conferir_pesos_unet(RAIZ) == 120
