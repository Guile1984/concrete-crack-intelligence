"""Testes da U-Net em CPU (rodam só na job dl do CI, marcador torch).

A rede é criada sem pesos pré-treinados: os testes conferem a arquitetura da
A68 (formatos, atalhos, normalização, saída em logits, número de parâmetros)
e que um passo de otimização reduz a perda, não a qualidade da segmentação.
O carregamento dos pesos é testado com um arquivo falso, o ``state_dict`` de
uma ResNet-18 aleatória numa pasta temporária, sem baixar nada (A69). As
BatchNorms do encoder fixas (A75) são testadas junto com as duas armadilhas do
PyTorch que elas evitam.
O torch é importado dentro das funções, para que a job core, sem torch,
consiga coletar este arquivo e apenas deixá-lo de fora pelo marcador.
"""

from pathlib import Path

import pytest

from concrete_crack.config.regras import REGRAS

pytestmark = pytest.mark.torch


@pytest.fixture(scope="module")
def rede():
    """A U-Net da A68, com pesos aleatórios e semente fixa, em avaliação."""
    import torch

    from concrete_crack.infrastructure.unet import UNetResNet18

    torch.manual_seed(0)
    modelo = UNetResNet18(
        REGRAS.canais_decoder_unet,
        REGRAS.modo_subida_unet,
        REGRAS.media_normalizacao,
        REGRAS.desvio_normalizacao,
        REGRAS.estatisticas_bn_encoder,
    )
    return modelo.eval()


def entrada(lado: int, n: int = 1):
    """Lote de imagens aleatórias em [0, 1], com semente fixa."""
    import torch

    gerador = torch.Generator().manual_seed(1)
    return torch.rand(n, 3, lado, lado, generator=gerador)


@pytest.mark.parametrize("lado", [512, 256])
def test_saida_tem_um_canal_e_o_tamanho_da_entrada(rede, lado: int) -> None:
    import torch

    with torch.no_grad():
        saida = rede(entrada(lado))
    assert saida.shape == (1, 1, lado, lado)
    assert torch.isfinite(saida).all()


def test_atalhos_e_fundo_tem_os_formatos_da_a68(rede) -> None:
    import torch

    with torch.no_grad():
        formatos = [tuple(t.shape) for t in rede.caracteristicas(entrada(512))]
    assert formatos == [
        (1, 64, 256, 256),
        (1, 64, 128, 128),
        (1, 128, 64, 64),
        (1, 256, 32, 32),
        (1, 512, 16, 16),
    ]


@pytest.mark.parametrize("formato", [(1, 3, 500, 512), (1, 3, 512, 500)])
def test_lado_que_nao_e_multiplo_de_32_e_recusado(rede, formato) -> None:
    import torch

    with pytest.raises(ValueError, match="múltiplas de 32"):
        rede(torch.zeros(formato))


def test_entrada_sem_tres_canais_e_recusada(rede) -> None:
    import torch

    with pytest.raises(ValueError, match="N, 3, H, W"):
        rede(torch.zeros(1, 1, 64, 64))


def test_normalizacao_zera_uma_entrada_igual_a_media(rede) -> None:
    import torch

    media = torch.tensor(REGRAS.media_normalizacao).view(1, 3, 1, 1)
    x = media.expand(1, 3, 64, 64)
    assert torch.allclose(rede.normalizar(x), torch.zeros(1, 3, 64, 64), atol=1e-7)


def test_normalizacao_vai_no_checkpoint_mas_nao_e_treinavel(rede) -> None:
    nomes_parametros = {nome for nome, _ in rede.named_parameters()}
    assert {"media", "desvio"} <= set(rede.state_dict())
    assert not {"media", "desvio"} & nomes_parametros


def test_saida_e_logit_sem_sigmoide(rede) -> None:
    import copy

    import torch

    modelo = copy.deepcopy(rede)
    with torch.no_grad():
        modelo.cabeca.weight.zero_()
        for vies in (5.0, -5.0):
            modelo.cabeca.bias.fill_(vies)
            saida = modelo(entrada(64))
            assert torch.equal(saida, torch.full_like(saida, vies))


def test_convolucoes_antes_do_batchnorm_nao_tem_vies(rede) -> None:
    import torch

    convolucoes = [m for m in rede.decoder.modules() if isinstance(m, torch.nn.Conv2d)]
    assert len(convolucoes) == 10
    assert all(c.bias is None for c in convolucoes)
    assert rede.cabeca.bias is not None


def test_numero_de_parametros_e_o_da_conta_da_licao(rede) -> None:
    def contar(modulo) -> int:
        return sum(p.numel() for p in modulo.parameters())

    assert contar(rede.encoder) == 11_176_512
    assert contar(rede.decoder) + contar(rede.cabeca) == 3_151_569
    assert contar(rede) == 14_328_081


def test_fator_de_reducao_do_encoder_e_o_das_regras() -> None:
    from concrete_crack.infrastructure.unet import FATOR_REDUCAO

    assert FATOR_REDUCAO == REGRAS.fator_reducao_unet


def test_decoder_sem_um_bloco_por_reducao_e_recusado() -> None:
    from concrete_crack.infrastructure.unet import UNetResNet18

    with pytest.raises(ValueError, match="um bloco por redução"):
        UNetResNet18(
            (256, 128, 64, 32),
            REGRAS.modo_subida_unet,
            REGRAS.media_normalizacao,
            REGRAS.desvio_normalizacao,
            REGRAS.estatisticas_bn_encoder,
        )


def test_um_passo_de_otimizacao_reduz_a_perda(rede) -> None:
    import copy

    import torch

    torch.manual_seed(0)
    modelo = copy.deepcopy(rede).train()
    x = entrada(64, n=2)
    alvo = torch.rand(2, 1, 64, 64, generator=torch.Generator().manual_seed(2)) > 0.9
    perda = torch.nn.BCEWithLogitsLoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)
    antes = perda(modelo(x), alvo.float())
    otimizador.zero_grad()
    antes.backward()
    otimizador.step()
    with torch.no_grad():
        depois = perda(modelo(x), alvo.float())
    assert depois.item() < antes.item()


class NaoTensor:
    """Objeto qualquer, que um arquivo de pesos honesto não traria."""


def pesos_falsos(pasta: Path, editar=None) -> tuple[Path, str, dict]:
    """Grava o ``state_dict`` de uma ResNet-18 aleatória, como o do torchvision.

    Args:
        pasta: Pasta temporária do teste.
        editar: Função que altera o dicionário antes da gravação, ou None.

    Returns:
        O arquivo, o seu SHA-256 e o dicionário gravado.
    """
    import torch
    from torchvision.models import resnet18

    from concrete_crack.infrastructure.arquivos import sha256_do_arquivo

    torch.manual_seed(123)
    estado = resnet18(weights=None).state_dict()
    if editar is not None:
        editar(estado)
    caminho = pasta / "resnet18-00000000.pth"
    torch.save(estado, caminho)
    return caminho, sha256_do_arquivo(caminho), estado


def test_pesos_entram_no_encoder_e_o_decoder_nao_muda(rede, tmp_path: Path) -> None:
    import copy

    import torch

    from concrete_crack.infrastructure.unet import carregar_pesos_encoder

    modelo = copy.deepcopy(rede)
    decoder_antes = copy.deepcopy(modelo.decoder.state_dict())
    caminho, sha, estado = pesos_falsos(tmp_path)
    carregar_pesos_encoder(modelo, caminho, sha)
    recebido = modelo.encoder.state_dict()
    assert set(recebido) == set(estado) - {"fc.weight", "fc.bias"}
    assert len(recebido) == 120
    assert all(torch.equal(recebido[chave], estado[chave]) for chave in recebido)
    decoder_depois = modelo.decoder.state_dict()
    assert all(torch.equal(decoder_antes[c], decoder_depois[c]) for c in decoder_antes)


def test_hash_errado_e_recusado_antes_da_leitura(rede, tmp_path: Path) -> None:
    import copy

    from concrete_crack.infrastructure.unet import carregar_pesos_encoder

    caminho, _, _ = pesos_falsos(tmp_path)
    with pytest.raises(ValueError, match="hash dos pesos não confere"):
        carregar_pesos_encoder(copy.deepcopy(rede), caminho, "0" * 64)


def test_arquivo_sem_a_cabeca_de_classificacao_e_recusado(rede, tmp_path: Path) -> None:
    import copy

    from concrete_crack.infrastructure.unet import carregar_pesos_encoder

    def sem_fc(estado: dict) -> None:
        del estado["fc.weight"], estado["fc.bias"]

    caminho, sha, _ = pesos_falsos(tmp_path, sem_fc)
    with pytest.raises(ValueError, match="cabeça de classificação"):
        carregar_pesos_encoder(copy.deepcopy(rede), caminho, sha)


@pytest.mark.parametrize(
    ("editar", "trecho"),
    [
        (lambda estado: estado.pop("layer4.1.bn2.weight"), "Missing key"),
        (
            lambda estado: estado.update({"extra.weight": estado["fc.bias"]}),
            "Unexpected key",
        ),
        (
            lambda estado: estado.update({"conv1.weight": estado["conv1.weight"][:32]}),
            "size mismatch",
        ),
    ],
)
def test_chave_faltando_sobrando_ou_de_formato_errado_e_recusada(
    rede, tmp_path: Path, editar, trecho: str
) -> None:
    import copy

    from concrete_crack.infrastructure.unet import carregar_pesos_encoder

    caminho, sha, _ = pesos_falsos(tmp_path, editar)
    with pytest.raises(RuntimeError, match=trecho):
        carregar_pesos_encoder(copy.deepcopy(rede), caminho, sha)


def test_arquivo_com_objeto_que_nao_e_tensor_e_recusado(rede, tmp_path: Path) -> None:
    import copy
    import pickle

    from concrete_crack.infrastructure.unet import carregar_pesos_encoder

    def com_objeto(estado: dict) -> None:
        estado["intruso"] = NaoTensor()

    caminho, sha, _ = pesos_falsos(tmp_path, com_objeto)
    with pytest.raises(pickle.UnpicklingError):
        carregar_pesos_encoder(copy.deepcopy(rede), caminho, sha)


def nova_rede(estatisticas: str):
    """Uma U-Net nova, com semente fixa e as estatísticas pedidas."""
    import torch

    from concrete_crack.infrastructure.unet import UNetResNet18

    torch.manual_seed(0)
    return UNetResNet18(
        REGRAS.canais_decoder_unet,
        REGRAS.modo_subida_unet,
        REGRAS.media_normalizacao,
        REGRAS.desvio_normalizacao,
        estatisticas,
    )


def batchnorms(modulo) -> list:
    import torch

    return [m for m in modulo.modules() if isinstance(m, torch.nn.BatchNorm2d)]


def test_armadilha_1_requires_grad_false_nao_congela_a_batchnorm() -> None:
    """Lição 3.9, passo 4b: o lote (2, 4, 6, 8) leva a média acumulada de 0 a 0,5."""
    import torch

    bn = torch.nn.BatchNorm2d(1)
    for parametro in bn.parameters():
        parametro.requires_grad = False
    bn.train()
    bn(torch.tensor([2.0, 4.0, 6.0, 8.0]).view(4, 1, 1, 1))
    assert bn.running_mean.item() == pytest.approx(0.5)


def test_armadilha_2_train_do_modelo_desfaz_o_eval_de_um_submodulo() -> None:
    import torch

    modelo = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1), torch.nn.BatchNorm2d(1))
    modelo[1].eval()
    modelo.train()
    assert modelo[1].training


def test_batchnorms_do_encoder_ficam_em_avaliacao_depois_de_train() -> None:
    modelo = nova_rede("imagenet").train()
    assert len(modelo.batchnorms_encoder()) == 20
    assert not any(bn.training for bn in modelo.batchnorms_encoder())
    decoder = batchnorms(modelo.decoder)
    assert len(decoder) == 10
    assert all(bn.training for bn in decoder)


def test_forward_em_treino_nao_muda_as_estatisticas_do_encoder() -> None:
    import torch

    modelo = nova_rede("imagenet").train()
    antes_encoder = [bn.running_mean.clone() for bn in modelo.batchnorms_encoder()]
    antes_decoder = [bn.running_mean.clone() for bn in batchnorms(modelo.decoder)]
    with torch.no_grad():
        modelo(entrada(64, n=2))
    depois_encoder = [bn.running_mean for bn in modelo.batchnorms_encoder()]
    depois_decoder = [bn.running_mean for bn in batchnorms(modelo.decoder)]
    assert all(
        torch.equal(a, d) for a, d in zip(antes_encoder, depois_encoder, strict=True)
    )
    assert not any(
        torch.equal(a, d) for a, d in zip(antes_decoder, depois_decoder, strict=True)
    )


def test_eval_poe_todas_as_batchnorms_em_avaliacao() -> None:
    modelo = nova_rede("imagenet").eval()
    assert not any(bn.training for bn in batchnorms(modelo))


def test_estatisticas_de_lote_deixam_o_encoder_em_treino() -> None:
    modelo = nova_rede("lote").train()
    assert all(bn.training for bn in modelo.batchnorms_encoder())


def test_estatisticas_invalidas_sao_recusadas() -> None:
    with pytest.raises(ValueError, match="imagenet ou lote"):
        nova_rede("grupo")
