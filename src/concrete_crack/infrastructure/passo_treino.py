"""O passo de treino da U-Net (A71, A74, A75, A76).

A rede inicial nasce na CPU, com a semente dos pesos iniciais derivada de
(seed, 3) (A76); o AdamW tem dois grupos, o encoder (grupo 0) e o decoder com
a cabeça (grupo 1), com a taxa de cada um definida a cada passo pela
``ProgramacaoTaxa`` (A74, A75). O passo faz o forward no autocast, calcula a
perda em float32 e pula o passo inteiro se a perda não for finita: sem
backward e sem step (o AdamW não conta o passo), e com os buffers da rede
devolvidos ao que eram antes do forward, porque o forward em modo de treino
já teria mudado as estatísticas das BatchNorms do decoder com o lote ruim. Na
T4, usa o GradScaler e detecta o passo pulado por ele pela queda da escala;
nesse caso o forward foi finito, e as estatísticas do decoder ficam.
"""

import math
from contextlib import AbstractContextManager, nullcontext

import numpy as np
import torch
from torch import nn

from ..domain.estatisticas_epoca import Passo
from ..domain.programacao_taxa import ProgramacaoTaxa
from ..domain.sementes import semente_inteira
from .perda import PerdaBceDice
from .segmentador_unet import PRECISOES
from .unet import UNetResNet18

GRUPO_ENCODER = 0
GRUPO_DECODER = 1


def criar_unet_inicial(
    seed: int,
    proposito_pesos: int,
    canais_decoder: tuple[int, ...],
    modo_subida: str,
    media: tuple[float, float, float],
    desvio: tuple[float, float, float],
    estatisticas_bn_encoder: str,
) -> UNetResNet18:
    """Cria a U-Net na CPU, com os pesos aleatórios da semente (seed, 3).

    Os pesos do ImageNet vão para o encoder depois (``carregar_pesos_encoder``),
    e só então a rede vai para a GPU: assim, a mesma semente dá a mesma rede
    inicial em qualquer máquina.
    """
    torch.manual_seed(semente_inteira(seed, proposito_pesos))
    return UNetResNet18(
        canais_decoder, modo_subida, media, desvio, estatisticas_bn_encoder
    )


def criar_otimizador(
    modelo: UNetResNet18,
    betas: tuple[float, float],
    epsilon: float,
    decaimento: float,
) -> torch.optim.AdamW:
    """Cria o AdamW com o grupo do encoder (0) e o do decoder com a cabeça (1).

    As taxas começam em 0 e são definidas a cada passo por ``definir_taxas``.
    """
    encoder = list(modelo.encoder.parameters())
    do_encoder = {id(parametro) for parametro in encoder}
    resto = [p for p in modelo.parameters() if id(p) not in do_encoder]
    return torch.optim.AdamW(
        [{"params": encoder, "lr": 0.0}, {"params": resto, "lr": 0.0}],
        lr=0.0,
        betas=betas,
        eps=epsilon,
        weight_decay=decaimento,
    )


def definir_taxas(
    otimizador: torch.optim.Optimizer,
    programacao: ProgramacaoTaxa,
    passo: int,
    taxa: float,
    fracao_encoder: float,
) -> tuple[float, float]:
    """Define a taxa de cada grupo no passo global.

    Returns:
        (η do decoder, η do encoder).
    """
    eta_decoder = taxa * programacao.fator_decoder(passo)
    eta_encoder = taxa * fracao_encoder * programacao.fator_encoder(passo)
    otimizador.param_groups[GRUPO_ENCODER]["lr"] = eta_encoder
    otimizador.param_groups[GRUPO_DECODER]["lr"] = eta_decoder
    return eta_decoder, eta_encoder


def pesos_finitos(modelo: nn.Module) -> bool:
    """Se todos os parâmetros da rede são finitos (A79, regra 5)."""
    return all(bool(torch.isfinite(p).all()) for p in modelo.parameters())


class PassoTreino:
    """Executa um passo de treino sobre um lote já montado."""

    def __init__(
        self,
        modelo: UNetResNet18,
        otimizador: torch.optim.Optimizer,
        perda: PerdaBceDice,
        programacao: ProgramacaoTaxa,
        taxa: float,
        fracao_encoder: float,
        precisao: str,
        escalador: torch.amp.GradScaler | None,
    ) -> None:
        """Guarda os objetos do treino.

        Args:
            modelo: A U-Net, já no dispositivo do treino.
            otimizador: O AdamW de ``criar_otimizador``.
            perda: A perda da A71.
            programacao: A programação da taxa (A74, A75).
            taxa: ``REGRAS.taxa_aprendizado``.
            fracao_encoder: ``REGRAS.fracao_taxa_encoder``.
            precisao: "bfloat16", "float16" ou "float32" (sem autocast).
            escalador: O GradScaler, obrigatório em float16 e só nele.

        Raises:
            ValueError: Se a precisão for desconhecida ou o GradScaler não
                combinar com ela.
        """
        if precisao not in PRECISOES:
            raise ValueError("A precisão deve ser float32, bfloat16 ou float16.")
        if (precisao == "float16") != (escalador is not None):
            raise ValueError("O GradScaler é obrigatório em float16 e só nele (A76).")
        self.modelo = modelo
        self.otimizador = otimizador
        self.perda = perda
        self.programacao = programacao
        self.taxa = taxa
        self.fracao_encoder = fracao_encoder
        self.precisao = precisao
        self.escalador = escalador

    def _contexto(self, dispositivo: torch.device) -> AbstractContextManager:
        tipo = PRECISOES[self.precisao]
        if tipo is None:
            return nullcontext()
        return torch.autocast(device_type=dispositivo.type, dtype=tipo)

    def __call__(
        self, imagens: np.ndarray, mascaras: np.ndarray, passo: int
    ) -> tuple[Passo, tuple[float, float]]:
        """Treina um lote.

        Args:
            imagens: Lote (N, 3, H, W) em float32, de ``montar_lote``.
            mascaras: Lote (N, 1, H, W) em float32, de ``montar_lote``.
            passo: O passo global, contado a partir de 0.

        Returns:
            O ``Passo`` (BCE, 1 − Dice e se o GradScaler o pulou) e os η
            (decoder, encoder) usados.

        Raises:
            RuntimeError: Se a rede não estiver em modo de treino.
        """
        if not self.modelo.training:
            raise RuntimeError("A rede deve estar em modo de treino.")
        etas = definir_taxas(
            self.otimizador, self.programacao, passo, self.taxa, self.fracao_encoder
        )
        dispositivo = next(self.modelo.parameters()).device
        x = torch.from_numpy(imagens).to(dispositivo)
        y = torch.from_numpy(mascaras).to(dispositivo)
        self.otimizador.zero_grad(set_to_none=True)
        buffers_antes = [b.clone() for b in self.modelo.buffers()]
        with self._contexto(dispositivo):
            logits = self.modelo(x)
        bce, dice = self.perda.componentes(logits.float(), y)
        perda_bce = bce.item()
        perda_dice = 1.0 - dice.item()
        if not (math.isfinite(perda_bce) and math.isfinite(perda_dice)):
            self.otimizador.zero_grad(set_to_none=True)
            with torch.no_grad():
                for buffer, antes in zip(
                    self.modelo.buffers(), buffers_antes, strict=True
                ):
                    buffer.copy_(antes)
            return Passo(perda_bce, perda_dice, False), etas
        total = self.perda.peso_bce * bce + self.perda.peso_dice * (1 - dice)
        if self.escalador is None:
            total.backward()
            self.otimizador.step()
            return Passo(perda_bce, perda_dice, False), etas
        escala_antes = self.escalador.get_scale()
        self.escalador.scale(total).backward()
        self.escalador.step(self.otimizador)
        self.escalador.update()
        pulado = self.escalador.get_scale() < escala_antes
        return Passo(perda_bce, perda_dice, pulado), etas
