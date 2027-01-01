"""Os adaptadores dos ports do treino (Sprint 3b, peça 9, commit 9.6).

Ligam o serviço de treino às peças reais: o ``PassoTreino`` com a memória do
CUDA, a leitura dos tiles em PNG, o ``GuardaCheckpoints`` com a rede, o AdamW,
o GradScaler, a identidade, a precisão e a seed, e o registro em JSON.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ..domain.cabecalho_execucao import RegistroExecucao
from ..domain.candidatos import Candidato
from ..domain.estatisticas_epoca import Passo
from ..domain.identidade_execucao import IdentidadeExecucao
from ..ports.treino import Retomada
from .checkpoints import GuardaCheckpoints, PontoRetomada
from .passo_treino import PassoTreino, pesos_finitos
from .registro_execucao_json import gravar_registro
from .tiles_treino_png import ler_lote


class ExecutorTorch:
    """Cumpre o ``ExecutorPassos`` com o ``PassoTreino``."""

    def __init__(self, passo: PassoTreino) -> None:
        """Guarda o passo de treino, que já tem a rede e o otimizador."""
        self.passo = passo

    def _cuda(self) -> torch.device | None:
        dispositivo = next(self.passo.modelo.parameters()).device
        return dispositivo if dispositivo.type == "cuda" else None

    def treinar(
        self, imagens: np.ndarray, mascaras: np.ndarray, passo: int
    ) -> tuple[Passo, tuple[float, float]]:
        """Treina um lote no passo global."""
        return self.passo(imagens, mascaras, passo)

    def pesos_finitos(self) -> bool:
        """Se todos os parâmetros da rede são finitos."""
        return pesos_finitos(self.passo.modelo)

    def zerar_pico_memoria(self) -> None:
        """Zera o pico de memória do CUDA; na CPU, nada a fazer."""
        cuda = self._cuda()
        if cuda is not None:
            torch.cuda.reset_peak_memory_stats(cuda)

    def pico_memoria_bytes(self) -> int:
        """O pico de memória do CUDA desde o último zerar; 0 na CPU."""
        cuda = self._cuda()
        return 0 if cuda is None else int(torch.cuda.max_memory_allocated(cuda))


class LeitorTilesPng:
    """Cumpre o ``LeitorTiles`` com os PNG do comando ``tiles``."""

    def __init__(
        self, pasta_tiles: Path, fator: int = 1, regra_mascara: str = "maioria"
    ) -> None:
        """Guarda de onde e como os tiles são lidos.

        Args:
            pasta_tiles: A pasta dos tiles da fonte.
            fator: O fator de redução da escala do treino.
            regra_mascara: ``REGRAS.regra_mascara_reduzida``.
        """
        self.pasta_tiles = pasta_tiles
        self.fator = fator
        self.regra_mascara = regra_mascara

    def ler_lote(self, ids: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Lê os tiles de um lote, na ordem dos identificadores."""
        return ler_lote(self.pasta_tiles, ids, self.fator, self.regra_mascara)


class ArmazemTorch:
    """Cumpre o ``ArmazemCheckpoints`` com o ``GuardaCheckpoints``."""

    def __init__(
        self,
        guarda: GuardaCheckpoints,
        passo: PassoTreino,
        identidade: IdentidadeExecucao,
        seed: int,
    ) -> None:
        """Guarda os objetos que o ``last`` salva e confere.

        Args:
            guarda: Os arquivos de checkpoint do treino.
            passo: O passo de treino, com a rede, o otimizador, a precisão e
                o GradScaler.
            identidade: Commit e hash das regras desta sessão.
            seed: A seed do plano.
        """
        self.guarda = guarda
        self.passo = passo
        self.identidade = identidade
        self.seed = seed

    def retomar(self) -> Retomada | None:
        """Restaura o ``last`` do ``GuardaCheckpoints``, conferindo também a seed.

        Raises:
            ValueError: Se a identidade, a precisão ou a seed forem outras.
        """
        ponto = self.guarda.retomar(
            self.passo.modelo,
            self.passo.otimizador,
            self.passo.escalador,
            self.identidade,
            self.passo.precisao,
        )
        if ponto is None:
            return None
        if ponto.seed != self.seed:
            raise ValueError(
                f"A retomada foi recusada: o last é da seed {ponto.seed}, e o "
                f"plano é da seed {self.seed}."
            )
        return Retomada(ponto.epoca, ponto.passo, ponto.candidatos)

    def gravar_last(self, retomada: Retomada) -> None:
        """Grava o ``last`` do fim de uma época."""
        ponto = PontoRetomada(
            retomada.epoca, retomada.passo, self.seed, retomada.candidatos
        )
        self.guarda.gravar_last(
            self.passo.modelo,
            self.passo.otimizador,
            self.passo.escalador,
            ponto,
            self.identidade,
            self.passo.precisao,
        )

    def gravar_candidato(self, candidato: Candidato) -> None:
        """Grava os pesos atuais da rede como candidato."""
        self.guarda.gravar_candidato(self.passo.modelo, candidato)

    def apagar_candidato(self, epoca: int) -> None:
        """Apaga o candidato de uma época."""
        self.guarda.apagar_candidato(epoca)


class GravadorRegistroJson:
    """Cumpre o ``GravadorRegistro`` com o JSON conferido da A79."""

    def __init__(self, destino: Path) -> None:
        """Guarda o arquivo ``<experiment_id>.json`` do registro."""
        self.destino = destino

    def gravar(self, registro: RegistroExecucao) -> None:
        """Grava o registro inteiro com gravação conferida."""
        gravar_registro(registro, self.destino)
