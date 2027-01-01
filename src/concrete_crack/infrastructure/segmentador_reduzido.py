"""Um ``Segmentador`` que trabalha na foto reduzida (Sprint 4b; A98, A106).

Recebe a foto na resolução nativa, reduz pela mesma média de blocos dos tiles
do treino, passa a foto reduzida ao segmentador de dentro e amplia o mapa dele
pela interpolação bilinear. Quem chama recebe um mapa na resolução nativa: o
limiar, as métricas e a validação não sabem em que escala a rede trabalhou, e
as duas redes são medidas pelo mesmo código. Sem torch.
"""

import numpy as np

from ..domain.ampliacao import ampliar_bilinear
from ..domain.pixels import reduzir_foto
from ..ports.segmentador import Segmentador


class SegmentadorReduzido:
    """Põe a redução e a ampliação em volta de outro segmentador."""

    def __init__(self, interno: Segmentador, fator: int) -> None:
        """Guarda o segmentador da foto reduzida.

        Args:
            interno: O segmentador que recebe a foto reduzida.
            fator: O fator de redução, maior que 1.

        Raises:
            ValueError: Se o fator não reduzir a foto.
        """
        if fator < 2:
            raise ValueError("O fator de redução deve ser pelo menos 2.")
        self.interno = interno
        self.fator = fator

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        """Calcula o mapa de uma foto, na resolução em que ela chegou.

        Args:
            imagem: Imagem RGB ``uint8`` inteira, com lados divisíveis pelo
                fator.

        Returns:
            Mapa ``float32`` (altura, largura) em [0, 1].

        Raises:
            ValueError: Se a imagem não for ``uint8``, ou o fator não dividir os
                lados dela.
        """
        reduzido = self.interno.mapear(reduzir_foto(imagem, self.fator))
        return ampliar_bilinear(reduzido, self.fator)
