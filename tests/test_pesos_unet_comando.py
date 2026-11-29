"""Testes do comando de download e conferência dos pesos da U-Net.

O download usa uma fonte falsa injetada: nada é baixado. A URL falsa traz no
nome o prefixo do SHA-256 do conteúdo, como as do torchvision. A conferência,
que precisa de torch, fica sob o marcador torch.
"""

import hashlib
import json
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_manifesto_pesos_unet, pasta_modelos
from concrete_crack.config.regras import REGRAS
from concrete_crack.presentation.pesos_unet import (
    baixar_pesos_unet,
    conferir_pesos_unet,
    main,
)

CONTEUDO = b"pesos falsos"


class FonteFalsa:
    """Substituto do torchvision e da rede, que grava um conteúdo fixo."""

    def __init__(self, conteudo: bytes = CONTEUDO, prefixo: str | None = None) -> None:
        self.conteudo = conteudo
        prefixo = prefixo or hashlib.sha256(conteudo).hexdigest()[:8]
        self.url = f"https://exemplo.org/models/resnet18-{prefixo}.pth"
        self.nomes: list[str] = []
        self.downloads: list[tuple[str, Path]] = []

    def url_de(self, nome: str) -> str:
        self.nomes.append(nome)
        return self.url

    def baixar(self, url: str, destino: Path) -> Path:
        self.downloads.append((url, destino))
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(self.conteudo)
        return destino


def raiz_vazia(tmp_path: Path) -> Path:
    raiz = tmp_path / "projeto"
    (raiz / "manifests").mkdir(parents=True)
    return raiz


def test_baixar_grava_o_manifesto_com_o_hash_recebido(tmp_path: Path) -> None:
    raiz = raiz_vazia(tmp_path)
    fonte = FonteFalsa()
    registro = baixar_pesos_unet(raiz, "2026-11-29", fonte.url_de, fonte.baixar)
    arquivo = pasta_modelos(raiz) / registro.arquivo
    assert fonte.nomes == [REGRAS.pesos_encoder_unet]
    assert fonte.downloads == [(fonte.url, arquivo)]
    assert registro.url == fonte.url
    assert registro.sha256 == hashlib.sha256(CONTEUDO).hexdigest()
    assert registro.tamanho_bytes == len(CONTEUDO)
    gravado = json.loads(caminho_manifesto_pesos_unet(raiz).read_text(encoding="utf-8"))
    assert gravado["sha256"] == registro.sha256
    assert gravado["arquivo"] == arquivo.name


def test_baixar_recusa_se_o_manifesto_ja_existe_e_nao_baixa(tmp_path: Path) -> None:
    raiz = raiz_vazia(tmp_path)
    primeira = FonteFalsa()
    baixar_pesos_unet(raiz, "2026-11-29", primeira.url_de, primeira.baixar)
    antes = caminho_manifesto_pesos_unet(raiz).read_bytes()
    segunda = FonteFalsa()
    with pytest.raises(FileExistsError, match="não se refaz"):
        baixar_pesos_unet(raiz, "2026-11-30", segunda.url_de, segunda.baixar)
    assert segunda.downloads == []
    assert caminho_manifesto_pesos_unet(raiz).read_bytes() == antes


def test_hash_sem_o_prefixo_publicado_nao_grava_manifesto(tmp_path: Path) -> None:
    raiz = raiz_vazia(tmp_path)
    fonte = FonteFalsa(prefixo="00000000")
    with pytest.raises(ValueError, match="prefixo publicado"):
        baixar_pesos_unet(raiz, "2026-11-29", fonte.url_de, fonte.baixar)
    assert not caminho_manifesto_pesos_unet(raiz).exists()


def test_main_baixar_devolve_2_quando_o_manifesto_ja_existe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raiz = raiz_vazia(tmp_path)
    fonte = FonteFalsa()
    baixar_pesos_unet(raiz, "2026-11-29", fonte.url_de, fonte.baixar)
    assert main(["--raiz", str(raiz), "baixar"]) == 2
    assert "não se refaz" in capsys.readouterr().err


def test_main_conferir_sem_manifesto_devolve_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--raiz", str(raiz_vazia(tmp_path)), "conferir"]) == 2
    assert "Erro:" in capsys.readouterr().err


@pytest.fixture
def raiz_com_pesos(tmp_path: Path) -> Path:
    """Raiz com o state_dict de uma ResNet-18 aleatória baixado e registrado."""
    import io

    import torch
    from torchvision.models import resnet18

    torch.manual_seed(123)
    memoria = io.BytesIO()
    torch.save(resnet18(weights=None).state_dict(), memoria)
    fonte = FonteFalsa(conteudo=memoria.getvalue())
    raiz = raiz_vazia(tmp_path)
    baixar_pesos_unet(raiz, "2026-11-29", fonte.url_de, fonte.baixar)
    return raiz


@pytest.mark.torch
def test_conferir_carrega_as_120_chaves_do_encoder(raiz_com_pesos: Path) -> None:
    assert conferir_pesos_unet(raiz_com_pesos) == 120


@pytest.mark.torch
def test_conferir_recusa_arquivo_alterado_depois_do_download(
    raiz_com_pesos: Path,
) -> None:
    manifesto = json.loads(
        caminho_manifesto_pesos_unet(raiz_com_pesos).read_text(encoding="utf-8")
    )
    with (pasta_modelos(raiz_com_pesos) / manifesto["arquivo"]).open("ab") as saida:
        saida.write(b"\0")
    with pytest.raises(ValueError, match="hash dos pesos não confere"):
        conferir_pesos_unet(raiz_com_pesos)


@pytest.mark.torch
def test_main_conferir_mostra_as_chaves_carregadas(
    raiz_com_pesos: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--raiz", str(raiz_com_pesos), "conferir"]) == 0
    assert "120 chaves" in capsys.readouterr().out
