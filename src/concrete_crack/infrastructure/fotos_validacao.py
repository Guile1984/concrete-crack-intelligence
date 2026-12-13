"""As fotos de validação inteiras, preparadas e conferidas (A52, A54, A77).

Cada foto é preparada pelas mesmas funções do comando ``tiles``: a foto bruta
com a orientação EXIF aplicada (A34), a máscara bruta binarizada pela A41 e a
preparação da escala nativa. Antes de ser entregue, a foto inteira e a máscara
inteira são conferidas contra os hashes do manifesto de pixels; qualquer
diferença interrompe a validação. As fotos são lidas uma por vez, a cada
época, para não ocupar a memória com todas ao mesmo tempo. Sem torch.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..domain.alinhamento import marcar_fissura
from ..domain.orientacao import aplicar_orientacao
from ..domain.pixels import hash_pixels
from ..domain.preparacao import preparar_escalas
from .imagens import ler_cabecalho, ler_cinza, ler_rgb

FATOR_NATIVO = 1
FISSURA = 255


@dataclass(frozen=True, slots=True)
class FotoValidacao:
    """Onde está uma foto de validação e o que ela deve ter.

    Attributes:
        foto: A foto bruta.
        mascara: A máscara bruta pareada com ela.
        sha256_foto: Hash da foto preparada na escala nativa (manifesto).
        sha256_mascara: Hash da máscara preparada na escala nativa (manifesto).
    """

    foto: Path
    mascara: Path
    sha256_foto: str
    sha256_mascara: str


def preparar_foto_validacao(
    item: FotoValidacao, limiar_binarizacao: int
) -> tuple[np.ndarray, np.ndarray]:
    """Prepara uma foto de validação e confere os hashes.

    Args:
        item: A foto, a máscara e os hashes esperados.
        limiar_binarizacao: ``REGRAS.limiar_binarizacao`` (A41).

    Returns:
        A foto RGB uint8 inteira e o gabarito booleano, na escala nativa.

    Raises:
        ValueError: Se a foto ou a máscara preparadas não tiverem os hashes
            do manifesto, ou tiverem tamanhos diferentes.
        FileNotFoundError: Se faltar algum dos arquivos.
    """
    orientacao = ler_cabecalho(item.foto).orientacao_exif
    foto = aplicar_orientacao(ler_rgb(item.foto, 1), orientacao)
    mascara = marcar_fissura(ler_cinza(item.mascara, 1), limiar_binarizacao)
    (nativa,) = preparar_escalas(foto, mascara, [FATOR_NATIVO])
    if hash_pixels(nativa.foto) != item.sha256_foto:
        raise ValueError(f"A foto {item.foto.name} não confere com o manifesto.")
    if hash_pixels(nativa.mascara) != item.sha256_mascara:
        raise ValueError(f"A máscara de {item.foto.name} não confere com o manifesto.")
    return nativa.foto, nativa.mascara == FISSURA


class FotosValidacaoBrutas:
    """Percorre as fotos de validação, preparando e conferindo uma por vez."""

    def __init__(self, itens: Sequence[FotoValidacao], limiar_binarizacao: int) -> None:
        """Guarda a lista, na ordem em que as fotos serão entregues.

        Raises:
            ValueError: Se a lista estiver vazia.
        """
        if not itens:
            raise ValueError("A validação precisa de pelo menos uma foto.")
        self.itens = tuple(itens)
        self.limiar_binarizacao = limiar_binarizacao

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Entrega (foto, gabarito) de cada foto, na ordem da lista."""
        for item in self.itens:
            yield preparar_foto_validacao(item, self.limiar_binarizacao)
