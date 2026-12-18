"""A fábrica dos segmentadores dos candidatos, com a U-Net real (passo 11c).

Roda na job dl (marcador torch). Grava um candidato de uma U-Net nova numa
pasta temporária, como o treino grava (com o recibo), e confere que a fábrica
o carrega conferido, recusa um arquivo de outro candidato e prevê na CPU, em
float32 e com a sobreposição de 50%, uma foto de 128 × 128 em tiles de 64.
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.candidatos import Candidato

pytestmark = pytest.mark.torch

LADO = 64
CANDIDATO = Candidato(epoca=5, dice=0.8125, limiar=0.45)


def fabrica_com_candidato(pasta: Path):
    from concrete_crack.infrastructure.checkpoints import GuardaCheckpoints
    from concrete_crack.infrastructure.escolha_torch import FabricaCandidatosTorch
    from concrete_crack.infrastructure.unet import UNetResNet18

    guarda = GuardaCheckpoints(pasta, REGRAS.copias_last)
    modelo = UNetResNet18(
        REGRAS.canais_decoder_unet,
        REGRAS.modo_subida_unet,
        REGRAS.media_normalizacao,
        REGRAS.desvio_normalizacao,
        REGRAS.estatisticas_bn_encoder,
    )
    guarda.gravar_candidato(modelo, CANDIDATO)
    return FabricaCandidatosTorch(guarda, REGRAS, lado=LADO), guarda


def test_sha256_e_o_do_arquivo_conferido(tmp_path: Path) -> None:
    fabrica, guarda = fabrica_com_candidato(tmp_path)
    dados = guarda.caminho_candidato(5).read_bytes()
    assert fabrica.sha256(5) == hashlib.sha256(dados).hexdigest()


def test_segmentador_preve_na_cpu_em_float32_com_meia_sobreposicao(
    tmp_path: Path,
) -> None:
    fabrica, _ = fabrica_com_candidato(tmp_path)
    segmentador = fabrica.segmentador(CANDIDATO)
    assert segmentador.precisao == "float32"
    assert segmentador.passo == LADO // 2
    assert not segmentador.modelo.training
    imagem = np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    mapa = segmentador.mapear(imagem)
    assert mapa.shape == (128, 128)
    assert mapa.dtype.kind == "f"
    assert np.all((mapa >= 0) & (mapa <= 1))


def test_arquivo_de_outro_candidato_e_recusado(tmp_path: Path) -> None:
    fabrica, _ = fabrica_com_candidato(tmp_path)
    with pytest.raises(ValueError, match="registro diz"):
        fabrica.segmentador(Candidato(epoca=5, dice=0.8, limiar=0.45))


def test_candidato_que_falta_e_recusado(tmp_path: Path) -> None:
    fabrica, _ = fabrica_com_candidato(tmp_path)
    with pytest.raises(FileNotFoundError, match="época 7"):
        fabrica.sha256(7)
    with pytest.raises(FileNotFoundError, match="época 7"):
        fabrica.segmentador(Candidato(epoca=7, dice=0.8, limiar=0.45))


def test_arquivo_alterado_depois_do_recibo_e_recusado(tmp_path: Path) -> None:
    fabrica, guarda = fabrica_com_candidato(tmp_path)
    caminho = guarda.caminho_candidato(5)
    dados = bytearray(caminho.read_bytes())
    dados[-1] ^= 1
    caminho.write_bytes(bytes(dados))
    with pytest.raises(FileNotFoundError, match="não confere"):
        fabrica.sha256(5)
