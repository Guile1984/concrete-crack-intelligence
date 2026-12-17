"""Os adaptadores torch da sonda (Sprint 3c, commit 10.3b, A80).

Cumprem os ports ``ExecutorSonda`` e ``FabricaSonda`` com as mesmas peças do
treino (``montar_passo`` e ``montar_segmentador``), mais o que só a sonda
pede (passo 10e, decisões 2 e 3):

- o passo termina com a sincronização do CUDA, para o relógio medir o
  trabalho da GPU, e não só o tempo de enfileirar;
- o hash é o SHA-256 de todos os tensores do ``state_dict``, em ordem de
  nome, com o nome, o tipo e a forma de cada um;
- o estado é exportado com ``torch.save`` num buffer de memória (rede,
  AdamW, GradScaler e geradores do torch) e importado numa rede nova;
- liberar solta a rede e devolve ao CUDA a memória em cache.
"""

import gc
import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from ..config.regras import RegrasPreRegistradas
from ..domain.estatisticas_epoca import Passo
from .passo_treino import PassoTreino
from .segmentador_unet import SegmentadorUNet
from .sessao_torch import ligar_determinismo, montar_passo, montar_segmentador
from .treino_torch import ExecutorTorch


def hash_dos_tensores(estado: dict[str, torch.Tensor]) -> str:
    """SHA-256 de todos os tensores, em ordem de nome, bit a bit."""
    soma = hashlib.sha256()
    for nome in sorted(estado):
        tensor = estado[nome].detach().cpu().contiguous()
        soma.update(f"{nome}|{tensor.dtype}|{tuple(tensor.shape)}\n".encode())
        soma.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return soma.hexdigest()


class ExecutorSondaTorch(ExecutorTorch):
    """O ``ExecutorTorch`` com sincronização, hash, exportação e liberação."""

    def treinar(
        self, imagens: np.ndarray, mascaras: np.ndarray, passo: int
    ) -> tuple[Passo, tuple[float, float]]:
        """Treina um lote e espera a GPU terminar."""
        resultado = super().treinar(imagens, mascaras, passo)
        cuda = self._cuda()
        if cuda is not None:
            torch.cuda.synchronize(cuda)
        return resultado

    def hash_pesos(self) -> str:
        """SHA-256 de todos os tensores da rede, parâmetros e buffers."""
        return hash_dos_tensores(self.passo.modelo.state_dict())

    def exportar_estado(self) -> bytes:
        """Rede, AdamW, GradScaler e geradores, serializados em memória."""
        escalador = self.passo.escalador
        estado = {
            "modelo": self.passo.modelo.state_dict(),
            "otimizador": self.passo.otimizador.state_dict(),
            "escalador": None if escalador is None else escalador.state_dict(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all()
            if self._cuda() is not None
            else None,
        }
        buffer = io.BytesIO()
        torch.save(estado, buffer)
        return buffer.getvalue()

    def importar_estado(self, estado: bytes) -> None:
        """Carrega um estado exportado por outro executor da mesma fábrica."""
        dispositivo = next(self.passo.modelo.parameters()).device
        lido = torch.load(io.BytesIO(estado), map_location=dispositivo)
        self.passo.modelo.load_state_dict(lido["modelo"])
        self.passo.otimizador.load_state_dict(lido["otimizador"])
        if self.passo.escalador is not None:
            self.passo.escalador.load_state_dict(lido["escalador"])
        torch.set_rng_state(lido["rng_cpu"].cpu())
        if lido["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in lido["rng_cuda"]])

    def liberar(self) -> None:
        """Solta a rede e devolve ao CUDA a memória em cache."""
        cuda = self._cuda()
        self.passo = None  # type: ignore[assignment]
        gc.collect()
        if cuda is not None:
            torch.cuda.empty_cache()


class FabricaSondaTorch:
    """Cria redes novas, todas com a mesma semente e os mesmos pesos ImageNet."""

    def __init__(
        self,
        regras: RegrasPreRegistradas,
        seed: int,
        passos_por_epoca: int,
        dispositivo: str,
        caminho_pesos: Path,
        sha256_pesos: str,
        lado: int | None = None,
    ) -> None:
        """Guarda o que toda rede nova precisa.

        Args:
            regras: ``REGRAS``.
            seed: A primeira seed de ``seeds_treino`` (A80, item 1).
            passos_por_epoca: Lotes por época, para a programação da taxa.
            dispositivo: "cuda" no Colab; "cpu" nos testes.
            caminho_pesos: Arquivo dos pesos ImageNet da ResNet-18.
            sha256_pesos: Hash do manifesto dos pesos (A69).
            lado: Lado dos tiles da validação; None usa o das regras.
        """
        self.regras = regras
        self.seed = seed
        self.passos_por_epoca = passos_por_epoca
        self.dispositivo = dispositivo
        self.caminho_pesos = caminho_pesos
        self.sha256_pesos = sha256_pesos
        self.lado = lado

    def _passo(self, precisao: str) -> PassoTreino:
        return montar_passo(
            self.regras,
            self.seed,
            self.passos_por_epoca,
            precisao,
            self.dispositivo,
            self.caminho_pesos,
            self.sha256_pesos,
        )

    def executor(self, precisao: str, deterministico: bool) -> ExecutorSondaTorch:
        """Liga ou desliga o modo e cria uma rede nova."""
        ligar_determinismo(deterministico, self.regras.permitir_tf32)
        return ExecutorSondaTorch(self._passo(precisao))

    def segmentador(self, precisao: str) -> SegmentadorUNet:
        """Uma rede nova, com o modo das regras, no segmentador da validação."""
        ligar_determinismo(self.regras.modo_deterministico, self.regras.permitir_tf32)
        modelo = self._passo(precisao).modelo
        return montar_segmentador(self.regras, modelo, precisao, self.lado)
