"""Testes do endereço e do download dos pesos do torchvision (sem rede).

O download é testado com uma URL ``file://`` para um arquivo local, que o
``urllib`` trata como qualquer outra URL. A leitura da URL no torchvision fica
sob o marcador torch.
"""

from pathlib import Path

import pytest

from concrete_crack.infrastructure.pesos_torchvision import baixar_url


def test_baixar_copia_o_conteudo_e_cria_as_pastas(tmp_path: Path) -> None:
    origem = tmp_path / "origem.bin"
    origem.write_bytes(b"pesos falsos")
    destino = tmp_path / "data" / "modelos" / "resnet18-00000000.pth"
    assert baixar_url(origem.as_uri(), destino) == destino
    assert destino.read_bytes() == b"pesos falsos"
    assert list(destino.parent.iterdir()) == [destino]


def test_download_que_falha_nao_deixa_arquivo_nenhum(tmp_path: Path) -> None:
    destino = tmp_path / "modelos" / "resnet18-00000000.pth"
    with pytest.raises(OSError):
        baixar_url((tmp_path / "nao_existe.bin").as_uri(), destino)
    assert list(destino.parent.iterdir()) == []


@pytest.mark.torch
def test_url_e_a_que_o_torchvision_declara_para_os_pesos_pre_registrados() -> None:
    from concrete_crack.config.regras import REGRAS
    from concrete_crack.domain.pesos_url import prefixo_sha256
    from concrete_crack.infrastructure.pesos_torchvision import url_pesos_resnet18

    url = url_pesos_resnet18(REGRAS.pesos_encoder_unet)
    assert url == "https://download.pytorch.org/models/resnet18-f37072fd.pth"
    assert prefixo_sha256(url.rsplit("/", 1)[1]) == "f37072fd"


@pytest.mark.torch
def test_nome_de_pesos_desconhecido_e_recusado() -> None:
    from concrete_crack.infrastructure.pesos_torchvision import url_pesos_resnet18

    with pytest.raises(KeyError):
        url_pesos_resnet18("IMAGENET9K_V9")
