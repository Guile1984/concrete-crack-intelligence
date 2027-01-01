"""A sessão de treino no PyTorch: GPU, determinismo e montagem (A76, passo 9l).

Três partes, chamadas pelo comando ``treino rodar`` nesta ordem:

1. ``ligar_determinismo``: a variável do cuBLAS, os algoritmos
   determinísticos e o TF32 desligado, antes de qualquer conta no CUDA.
2. ``nome_da_gpu`` e ``versoes_torch``: o que vai para o bloco B do registro.
3. ``montar_adaptadores``: a rede nasce na CPU com a semente (seed, 3),
   recebe os pesos ImageNet conferidos pelo hash, vai para o dispositivo, e
   só então nascem o AdamW, o GradScaler (só em float16), o passo, o
   segmentador da validação e o armazém dos checkpoints. As duas primeiras
   partes, ``montar_passo`` e ``montar_segmentador``, também servem à sonda
   (commit 10.3b), que monta redes sem armazém nem registro.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config.regras import RegrasPreRegistradas, lado_do_tile
from ..domain.identidade_execucao import IdentidadeExecucao
from ..domain.programacao_taxa import ProgramacaoTaxa
from ..ports.segmentador import Segmentador
from .checkpoints import GuardaCheckpoints
from .passo_treino import PassoTreino, criar_otimizador, criar_unet_inicial
from .perda import PerdaBceDice
from .segmentador_reduzido import SegmentadorReduzido
from .segmentador_unet import SegmentadorUNet
from .treino_torch import ArmazemTorch, ExecutorTorch, GravadorRegistroJson
from .unet import UNetResNet18, carregar_pesos_encoder

CUBLAS_DETERMINISTICO = ":4096:8"


def ligar_determinismo(deterministico: bool, permitir_tf32: bool) -> None:
    """Configura o PyTorch como a A76 (item 3 e item 4) manda.

    Tem de rodar antes da primeira conta no CUDA: o cuBLAS lê a variável
    quando cria o seu contexto.

    Args:
        deterministico: ``REGRAS.modo_deterministico``.
        permitir_tf32: ``REGRAS.permitir_tf32``.
    """
    if deterministico:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_DETERMINISTICO
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministico)
    torch.backends.cuda.matmul.allow_tf32 = permitir_tf32
    torch.backends.cudnn.allow_tf32 = permitir_tf32


def nome_da_gpu() -> str:
    """O nome da GPU 0, como o CUDA o informa.

    Raises:
        RuntimeError: Se não houver GPU com CUDA.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Não há GPU com CUDA nesta sessão (R21).")
    return torch.cuda.get_device_name(0)


def memoria_da_gpu() -> int:
    """A memória total da GPU 0, em bytes.

    Raises:
        RuntimeError: Se não houver GPU com CUDA.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Não há GPU com CUDA nesta sessão (R21).")
    return int(torch.cuda.get_device_properties(0).total_memory)


def versoes_torch() -> dict[str, str]:
    """As versões do torch, do torchvision, do CUDA e do cuDNN."""
    import torchvision

    cudnn = torch.backends.cudnn.version()
    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": str(torch.version.cuda),
        "cudnn": str(cudnn),
    }


@dataclass(frozen=True, slots=True)
class AdaptadoresTorch:
    """Os adaptadores reais dos ports do treino, já ligados entre si.

    Attributes:
        modelo: A U-Net, no dispositivo do treino.
        executor: O ``ExecutorTorch`` com o passo de treino.
        segmentador: O segmentador da validação de cada época.
        armazem: O ``ArmazemTorch`` com os checkpoints.
        gravador: O ``GravadorRegistroJson``.
    """

    modelo: UNetResNet18
    executor: ExecutorTorch
    segmentador: Segmentador
    armazem: ArmazemTorch
    gravador: GravadorRegistroJson


def montar_passo(
    regras: RegrasPreRegistradas,
    seed: int,
    passos_por_epoca: int,
    precisao: str,
    dispositivo: str,
    caminho_pesos: Path,
    sha256_pesos: str,
) -> PassoTreino:
    """Monta a rede e o passo de treino, na ordem da decisão 5 do passo 9l.

    A rede nasce na CPU com a semente (seed, 3), recebe os pesos ImageNet
    conferidos pelo hash e vai para o dispositivo; só então nascem o AdamW, o
    GradScaler (só em float16) e o passo.

    Args:
        regras: ``REGRAS``.
        seed: A seed do plano.
        passos_por_epoca: Lotes por época (1.056 no CCSD, A72).
        precisao: A precisão da GPU (``precisao_por_gpu``), ou "float32".
        dispositivo: "cuda" no Colab; "cpu" nos testes.
        caminho_pesos: Arquivo dos pesos ImageNet da ResNet-18.
        sha256_pesos: Hash do manifesto dos pesos (A69).

    Returns:
        O passo de treino, com a rede, o otimizador e o GradScaler.

    Raises:
        ValueError: Se o hash dos pesos não conferir.
    """
    modelo = criar_unet_inicial(
        seed,
        dict(regras.propositos_semente)["pesos_iniciais"],
        regras.canais_decoder_unet,
        regras.modo_subida_unet,
        regras.media_normalizacao,
        regras.desvio_normalizacao,
        regras.estatisticas_bn_encoder,
    )
    carregar_pesos_encoder(modelo, caminho_pesos, sha256_pesos)
    modelo = modelo.to(dispositivo)
    otimizador = criar_otimizador(
        modelo, regras.betas_adam, regras.epsilon_adam, regras.decaimento_pesos
    )
    escalador = torch.amp.GradScaler(dispositivo) if precisao == "float16" else None
    return PassoTreino(
        modelo,
        otimizador,
        PerdaBceDice(
            regras.peso_bce,
            regras.peso_dice,
            regras.epsilon_dice,
            regras.peso_positivo_bce,
        ),
        ProgramacaoTaxa(
            passos_por_epoca,
            regras.n_epocas,
            regras.epocas_aquecimento,
            regras.epocas_encoder_congelado,
            regras.epocas_aquecimento_encoder,
        ),
        regras.taxa_aprendizado,
        regras.fracao_taxa_encoder,
        precisao,
        escalador,
    )


def montar_segmentador(
    regras: RegrasPreRegistradas,
    modelo: UNetResNet18,
    precisao: str,
    lado: int | None = None,
    escala: int = 1,
) -> Segmentador:
    """O segmentador da validação de cada época (passo 9j, decisão 2).

    Args:
        regras: ``REGRAS``.
        modelo: A rede.
        precisao: A mesma precisão do treino.
        lado: Lado dos tiles; None usa o da escala (os testes usam fotos
            pequenas).
        escala: O fator de redução com que a rede treina; 1 é a nativa.

    Returns:
        A U-Net sozinha na escala nativa; na reduzida, a U-Net dentro do
        ``SegmentadorReduzido``. Nos dois casos, o mapa sai na resolução nativa.
    """
    unet = SegmentadorUNet(
        modelo,
        lado=lado_do_tile(regras, escala) if lado is None else lado,
        sobreposicao=regras.sobreposicao_validacao_epoca,
        fracao_sigma=regras.sigma_peso_tile,
        peso_minimo=regras.peso_minimo_tile,
        precisao=precisao,
        tamanho_lote=regras.tamanho_lote,
    )
    return unet if escala == 1 else SegmentadorReduzido(unet, escala)


def montar_adaptadores(
    regras: RegrasPreRegistradas,
    seed: int,
    passos_por_epoca: int,
    precisao: str,
    dispositivo: str,
    caminho_pesos: Path,
    sha256_pesos: str,
    identidade: IdentidadeExecucao,
    pasta_checkpoints: Path,
    destino_registro: Path,
    escala: int = 1,
) -> AdaptadoresTorch:
    """Monta a rede, o otimizador e os adaptadores, na ordem da decisão 5.

    Args:
        regras: ``REGRAS``.
        seed: A seed do plano.
        passos_por_epoca: Lotes por época (1.056 no CCSD, A72).
        precisao: A precisão da GPU (``precisao_por_gpu``), ou "float32".
        dispositivo: "cuda" no Colab; "cpu" nos testes.
        caminho_pesos: Arquivo dos pesos ImageNet da ResNet-18.
        sha256_pesos: Hash do manifesto dos pesos (A69).
        identidade: Commit e hash das regras desta sessão.
        pasta_checkpoints: A pasta dos checkpoints, no Drive.
        destino_registro: O registro ``<experiment_id>.json``, no Drive.
        escala: O fator de redução do plano; 1 é a nativa.

    Returns:
        Os adaptadores, prontos para o serviço de treino.

    Raises:
        ValueError: Se o hash dos pesos não conferir.
    """
    passo = montar_passo(
        regras,
        seed,
        passos_por_epoca,
        precisao,
        dispositivo,
        caminho_pesos,
        sha256_pesos,
    )
    armazem = ArmazemTorch(
        GuardaCheckpoints(pasta_checkpoints, regras.copias_last),
        passo,
        identidade,
        seed,
    )
    return AdaptadoresTorch(
        modelo=passo.modelo,
        executor=ExecutorTorch(passo),
        segmentador=montar_segmentador(regras, passo.modelo, precisao, escala=escala),
        armazem=armazem,
        gravador=GravadorRegistroJson(destino_registro),
    )
