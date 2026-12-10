"""Testes do adaptador U-Net do port Segmentador (A78), em CPU.

Rodam só na job dl do CI (marcador torch). A rede tem pesos aleatórios: os
testes conferem o caminho da foto até o mapa (corte, sigmoide, remontagem), o
modo ``eval`` com a volta ao modo de antes, e o float32 antes da sigmoide com
autocast, não a qualidade da segmentação. Tiles de 64 px com sobreposição 0,5
(passo 32) numa foto de 160 × 96 dão 4 colunas × 2 linhas = 8 tiles.
"""

import numpy as np
import pytest

from concrete_crack.config.regras import REGRAS

pytestmark = pytest.mark.torch

LADO = 64
LARGURA = 160
ALTURA = 96


def nova_rede():
    """Uma U-Net nova da A68, com semente fixa, em modo de treino."""
    import torch

    from concrete_crack.infrastructure.unet import UNetResNet18

    torch.manual_seed(0)
    return UNetResNet18(
        REGRAS.canais_decoder_unet,
        REGRAS.modo_subida_unet,
        REGRAS.media_normalizacao,
        REGRAS.desvio_normalizacao,
        REGRAS.estatisticas_bn_encoder,
    )


def segmentador(modelo, precisao: str = "float32", tamanho_lote: int = 8, **outros):
    """O adaptador com os pesos da A78 e tiles de 64 px."""
    from concrete_crack.infrastructure.segmentador_unet import SegmentadorUNet

    argumentos = {
        "lado": LADO,
        "sobreposicao": REGRAS.sobreposicao_previsao,
        "fracao_sigma": REGRAS.sigma_peso_tile,
        "peso_minimo": REGRAS.peso_minimo_tile,
        "precisao": precisao,
        "tamanho_lote": tamanho_lote,
    }
    argumentos.update(outros)
    return SegmentadorUNet(modelo, **argumentos)


def foto(altura: int = ALTURA, largura: int = LARGURA) -> np.ndarray:
    """Foto RGB uint8 aleatória, com semente fixa."""
    return np.random.default_rng(7).integers(
        0, 256, (altura, largura, 3), dtype=np.uint8
    )


@pytest.fixture(scope="module")
def rede():
    return nova_rede()


@pytest.fixture(scope="module")
def mapa_float32(rede) -> np.ndarray:
    return segmentador(rede).mapear(foto())


def batchnorms(modulo) -> list:
    import torch

    return [m for m in modulo.modules() if isinstance(m, torch.nn.BatchNorm2d)]


def test_cumpre_o_port_e_o_contrato_do_mapa(rede, mapa_float32) -> None:
    from concrete_crack.domain.posprocessamento import conferir_mapa
    from concrete_crack.ports.segmentador import Segmentador

    assert isinstance(segmentador(rede), Segmentador)
    conferir_mapa(mapa_float32, (ALTURA, LARGURA))
    assert mapa_float32.dtype == np.float32


def test_passo_vem_da_sobreposicao(rede) -> None:
    assert segmentador(rede).passo == 32
    assert segmentador(rede, sobreposicao=0.0).passo == LADO


def test_foto_de_um_tile_e_a_sigmoide_da_rede(rede) -> None:
    """Com um tile só, os pesos se cancelam e sobra a probabilidade da rede."""
    import torch

    imagem = foto(LADO, LADO)
    mapa = segmentador(rede).mapear(imagem)
    x = torch.from_numpy(imagem).permute(2, 0, 1).unsqueeze(0).float() / 255
    rede.eval()
    with torch.no_grad():
        esperado = torch.sigmoid(rede(x))[0, 0].numpy()
    rede.train()
    np.testing.assert_allclose(mapa, esperado, rtol=0, atol=1e-6)


@pytest.mark.parametrize("tamanho_lote", [1, 3])
def test_mapa_nao_depende_do_tamanho_do_lote(rede, mapa_float32, tamanho_lote) -> None:
    """8 tiles em lotes de 3 deixam um último lote de 2."""
    mapa = segmentador(rede, tamanho_lote=tamanho_lote).mapear(foto())
    np.testing.assert_allclose(mapa, mapa_float32, rtol=0, atol=1e-5)


def test_previsao_nao_muda_as_estatisticas_das_batchnorms() -> None:
    import torch

    modelo = nova_rede()
    antes = [bn.running_mean.clone() for bn in batchnorms(modelo)]
    segmentador(modelo).mapear(foto())
    depois = [bn.running_mean for bn in batchnorms(modelo)]
    assert len(antes) == 30
    assert all(torch.equal(a, d) for a, d in zip(antes, depois, strict=True))


def test_rede_recebida_em_treino_volta_em_treino_com_a_a75() -> None:
    modelo = nova_rede()
    segmentador(modelo).mapear(foto())
    assert modelo.training
    assert not any(bn.training for bn in modelo.batchnorms_encoder())
    assert all(bn.training for bn in batchnorms(modelo.decoder))


def test_rede_recebida_em_avaliacao_continua_em_avaliacao() -> None:
    modelo = nova_rede().eval()
    segmentador(modelo).mapear(foto())
    assert not any(m.training for m in modelo.modules())


def test_modo_volta_mesmo_com_erro_no_meio() -> None:
    modelo = nova_rede()

    def falhar(x):
        raise RuntimeError("falha no meio da previsão")

    modelo.forward = falhar
    with pytest.raises(RuntimeError, match="falha no meio"):
        segmentador(modelo).mapear(foto())
    assert modelo.training


@pytest.mark.parametrize("precisao", ["bfloat16", "float16"])
def test_autocast_fica_perto_do_float32(rede, mapa_float32, precisao) -> None:
    mapa = segmentador(rede, precisao=precisao).mapear(foto())
    assert mapa.dtype == np.float32
    np.testing.assert_allclose(mapa, mapa_float32, rtol=0, atol=5e-4)


@pytest.mark.parametrize(
    ("outros", "trecho"),
    [
        ({"precisao": "float64"}, "float32, bfloat16 ou float16"),
        ({"tamanho_lote": 0}, "lote deve ser positivo"),
        ({"sobreposicao": 1.0}, r"\[0, 1\)"),
        ({"sobreposicao": 0.3}, "passo inteiro"),
    ],
)
def test_parametros_invalidos_sao_recusados(rede, outros, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        segmentador(rede, **outros)


@pytest.mark.parametrize(
    "imagem",
    [
        np.zeros((ALTURA, LARGURA, 3), dtype=np.float32),
        np.zeros((ALTURA, LARGURA), dtype=np.uint8),
    ],
)
def test_imagem_que_nao_e_rgb_uint8_e_recusada(rede, imagem) -> None:
    with pytest.raises(ValueError, match="RGB uint8"):
        segmentador(rede).mapear(imagem)
