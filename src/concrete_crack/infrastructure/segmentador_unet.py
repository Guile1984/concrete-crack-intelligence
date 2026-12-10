"""Adaptador U-Net do port Segmentador, com a previsão em tiles da A78.

A foto inteira é cortada em tiles com sobreposição, os tiles passam pela rede
em lotes, e cada logit vira probabilidade antes da remontagem ponderada por
pesos gaussianos. A sigmoide vem antes da média para que cada tile conte pelo
que afirma, e não pelo tamanho do logit; e é calculada em float32, depois do
autocast, para a probabilidade não ser arredondada na grade do bfloat16.

A rede prevê em ``eval``, para o mapa não depender de quais tiles estão no
mesmo lote e para a previsão não mexer nas estatísticas das BatchNorms; no
fim, volta ao modo em que foi recebida, mesmo se houver erro no meio.
"""

from contextlib import AbstractContextManager, nullcontext

import numpy as np
import torch

from ..domain.remontagem import RemontagemPonderada, peso_gaussiano
from ..domain.tiles import grade
from .unet import UNetResNet18

PRECISOES = {
    "float32": None,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class SegmentadorUNet:
    """A U-Net atrás do port ``Segmentador``."""

    def __init__(
        self,
        modelo: UNetResNet18,
        lado: int,
        sobreposicao: float,
        fracao_sigma: float,
        peso_minimo: float,
        precisao: str,
        tamanho_lote: int,
    ) -> None:
        """Guarda a rede e prepara os pesos da remontagem.

        Args:
            modelo: A U-Net, já no dispositivo em que vai prever.
            lado: Lado do tile, em pixels.
            sobreposicao: Fração do lado em que tiles vizinhos se sobrepõem
                (``REGRAS.sobreposicao_previsao`` ou
                ``REGRAS.sobreposicao_validacao_epoca``).
            fracao_sigma: σ da gaussiana, como fração do lado.
            peso_minimo: Piso do peso gaussiano.
            precisao: "bfloat16" ou "float16" (de ``REGRAS.precisao_por_gpu``),
                ou "float32", sem autocast, para a CPU e a referência.
            tamanho_lote: Tiles por forward; não muda o mapa, só a memória.

        Raises:
            ValueError: Se a precisão não for conhecida, o lote não for
                positivo, ou a sobreposição não der um passo inteiro de pixels.
        """
        if precisao not in PRECISOES:
            raise ValueError("A precisão deve ser float32, bfloat16 ou float16.")
        if tamanho_lote < 1:
            raise ValueError("O tamanho do lote deve ser positivo.")
        if not 0 <= sobreposicao < 1:
            raise ValueError("A sobreposição deve estar em [0, 1).")
        passo = lado * (1 - sobreposicao)
        if passo < 1 or not float(passo).is_integer():
            raise ValueError("A sobreposição deve dar um passo inteiro de pixels.")
        self.modelo = modelo
        self.lado = lado
        self.passo = int(passo)
        self.pesos = peso_gaussiano(lado, fracao_sigma, peso_minimo)
        self.precisao = precisao
        self.tamanho_lote = tamanho_lote

    def _contexto_precisao(self, dispositivo: torch.device) -> AbstractContextManager:
        """O autocast da precisão pedida, ou nenhum, em float32."""
        tipo = PRECISOES[self.precisao]
        if tipo is None:
            return nullcontext()
        return torch.autocast(device_type=dispositivo.type, dtype=tipo)

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        """Calcula o mapa de probabilidade de fissura de uma foto.

        Args:
            imagem: Imagem RGB ``uint8`` inteira, de formato (altura, largura,
                3), com lados de pelo menos um tile.

        Returns:
            Mapa ``float32`` (altura, largura) em [0, 1]: a média, ponderada
            pelos pesos gaussianos, das probabilidades dos tiles que cobrem
            cada pixel.

        Raises:
            ValueError: Se a imagem não for RGB ``uint8`` ou for menor que um
                tile.
        """
        if imagem.dtype != np.uint8 or imagem.ndim != 3 or imagem.shape[2] != 3:
            raise ValueError("A imagem deve ser RGB uint8 (altura, largura, 3).")
        altura, largura = imagem.shape[:2]
        tiles = grade(largura, altura, self.lado, self.passo)
        remontagem = RemontagemPonderada(largura, altura, self.pesos)
        dispositivo = next(self.modelo.parameters()).device
        estava_em_treino = self.modelo.training
        self.modelo.eval()
        try:
            with torch.inference_mode():
                for inicio in range(0, len(tiles), self.tamanho_lote):
                    lote = tiles[inicio : inicio + self.tamanho_lote]
                    recortes = np.stack(
                        [imagem[t.y : t.y + t.lado, t.x : t.x + t.lado] for t in lote]
                    )
                    x = torch.from_numpy(recortes).to(dispositivo)
                    x = x.permute(0, 3, 1, 2).float().div(255)
                    with self._contexto_precisao(dispositivo):
                        logits = self.modelo(x)
                    probabilidades = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
                    for tile, mapa in zip(lote, probabilidades, strict=True):
                        remontagem.somar(tile, mapa)
        finally:
            self.modelo.train(estava_em_treino)
        return remontagem.resultado()
