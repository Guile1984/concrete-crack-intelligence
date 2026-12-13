"""Testes da sessão torch: determinismo e montagem dos adaptadores (9l).

Rodam na job dl (marcador torch), em CPU. Os pesos ImageNet são substituídos
por um arquivo da ResNet-18 do torchvision com pesos aleatórios, gravado numa
pasta temporária: o que se testa é a conferência e a ordem da montagem, não
os valores do ImageNet.
"""

from pathlib import Path

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.identidade_execucao import IdentidadeExecucao

pytestmark = pytest.mark.torch

SEED = REGRAS.seeds_treino[0]
IDENTIDADE = IdentidadeExecucao("a" * 40, "b" * 64)


@pytest.fixture(scope="module")
def pesos(tmp_path_factory) -> tuple[Path, str]:
    import torch
    from torchvision.models import resnet18

    from concrete_crack.infrastructure.arquivos import sha256_do_arquivo

    torch.manual_seed(7)
    caminho = tmp_path_factory.mktemp("modelos") / "resnet18-teste.pth"
    torch.save(resnet18(weights=None).state_dict(), caminho)
    return caminho, sha256_do_arquivo(caminho)


def montar(pasta: Path, pesos: tuple[Path, str], precisao: str = "float32"):
    from concrete_crack.infrastructure.sessao_torch import montar_adaptadores

    caminho, sha = pesos
    return montar_adaptadores(
        REGRAS,
        SEED,
        1056,
        precisao,
        "cpu",
        caminho,
        sha,
        IDENTIDADE,
        pasta / "checkpoints",
        pasta / "teste.json",
    )


def test_montagem_segue_as_regras(tmp_path: Path, pesos) -> None:
    import torch

    adaptadores = montar(tmp_path, pesos)
    passo = adaptadores.executor.passo
    estado = torch.load(pesos[0], weights_only=True)
    encoder = adaptadores.modelo.encoder.state_dict()
    assert all(torch.equal(encoder[k], estado[k]) for k in encoder)
    assert passo.modelo is adaptadores.modelo is adaptadores.segmentador.modelo
    assert passo.escalador is None and passo.precisao == "float32"
    assert passo.programacao.passos_por_epoca == 1056
    assert passo.programacao.n_epocas == REGRAS.n_epocas
    grupos = [
        sum(p.numel() for p in grupo["params"])
        for grupo in passo.otimizador.param_groups
    ]
    assert grupos == [11_176_512, 3_151_569]
    assert adaptadores.segmentador.lado == REGRAS.lado_tile_nativo
    assert adaptadores.segmentador.passo == REGRAS.lado_tile_nativo
    assert adaptadores.segmentador.tamanho_lote == REGRAS.tamanho_lote
    assert adaptadores.armazem.seed == SEED
    assert adaptadores.armazem.identidade == IDENTIDADE
    assert adaptadores.modelo.training


def test_mesma_seed_da_a_mesma_rede_inicial(tmp_path: Path, pesos) -> None:
    import torch

    um = montar(tmp_path / "um", pesos).modelo.state_dict()
    outro = montar(tmp_path / "outro", pesos).modelo.state_dict()
    assert all(torch.equal(um[k], outro[k]) for k in um)


def test_float16_leva_o_gradscaler(tmp_path: Path, pesos) -> None:
    import torch

    passo = montar(tmp_path, pesos, "float16").executor.passo
    assert isinstance(passo.escalador, torch.amp.GradScaler)


def test_pesos_com_hash_errado_sao_recusados(tmp_path: Path, pesos) -> None:
    caminho, _ = pesos
    with pytest.raises(ValueError, match="hash dos pesos"):
        montar(tmp_path, (caminho, "0" * 64))
    assert not (tmp_path / "checkpoints").exists()


@pytest.fixture
def estado_do_torch(monkeypatch):
    """Devolve o determinismo e o TF32 ao que eram, para não afetar outros testes."""
    import torch

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    antes = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    yield
    torch.use_deterministic_algorithms(antes[0])
    torch.backends.cudnn.benchmark = antes[1]
    torch.backends.cuda.matmul.allow_tf32 = antes[2]
    torch.backends.cudnn.allow_tf32 = antes[3]


def test_determinismo_ligado_como_a_a76(estado_do_torch) -> None:
    import os

    import torch

    from concrete_crack.infrastructure.sessao_torch import ligar_determinismo

    torch.backends.cudnn.allow_tf32 = True
    ligar_determinismo(REGRAS.modo_deterministico, REGRAS.permitir_tf32)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False


def test_sem_gpu_a_sessao_e_recusada() -> None:
    import torch

    from concrete_crack.infrastructure.sessao_torch import nome_da_gpu

    if torch.cuda.is_available():
        pytest.skip("Esta máquina tem GPU.")
    with pytest.raises(RuntimeError, match="R21"):
        nome_da_gpu()


def test_versoes_trazem_o_que_o_registro_pede() -> None:
    from concrete_crack.infrastructure.sessao_torch import versoes_torch

    assert set(versoes_torch()) == {"torch", "torchvision", "cuda", "cudnn"}
