"""Os tiles do treino, do índice ao lote aumentado (A52, A72, A73, A76).

Funções puras, sem disco e sem torch. Um tile do treino é identificado por
``"<nome da foto sem extensão>/<x>_<y>"``, o mesmo caminho da pasta em que o
comando ``tiles`` o grava. O aumento de cada tile de um lote sai do gerador da
coordenada (seed, época, lote, posição no lote, propósito), com a época
contada a partir de 1 e o lote e a posição a partir de 0; o propósito fica
sempre no fim da tupla (A76). O lote sai em arrays do NumPy, em float32,
prontos para virar tensores no passo de treino.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from .aumento import Aumento, aplicar_aumento, sortear_aumento
from .divisao import TREINO
from .indice_tiles import IndiceTiles
from .sementes import gerador_por_coordenada

FATOR_NATIVO = 1
MAXIMO_UINT8 = 255


def nome_da_foto(foto: str) -> str:
    """O nome de uma foto do manifesto, sem pastas e sem extensão."""
    base = foto.rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[0] if "." in base else base


def id_do_tile(nome: str, x: int, y: int) -> str:
    """Monta o identificador de um tile.

    Raises:
        ValueError: Se o nome for vazio ou tiver ``/``, ou se x ou y forem
            negativos.
    """
    if not nome or "/" in nome:
        raise ValueError("O nome da foto deve ser não vazio e sem '/'.")
    if x < 0 or y < 0:
        raise ValueError("As posições do tile não podem ser negativas.")
    return f"{nome}/{x}_{y}"


def ler_id(id_tile: str) -> tuple[str, int, int]:
    """Separa o identificador de um tile em nome, x e y.

    Raises:
        ValueError: Se o identificador não tiver o formato ``nome/x_y``.
    """
    partes = id_tile.split("/")
    posicao = partes[-1].split("_") if len(partes) == 2 else []
    if len(posicao) != 2 or not all(p.isdigit() for p in posicao):
        raise ValueError(f"O identificador {id_tile!r} não tem o formato nome/x_y.")
    return partes[0], int(posicao[0]), int(posicao[1])


def ids_do_treino(indice: IndiceTiles) -> tuple[str, ...]:
    """Os tiles nativos das fotos do treino, em ordem de leitura.

    Raises:
        ValueError: Se uma foto do treino não tiver a grade nativa, ou se dois
            tiles tiverem o mesmo identificador.
    """
    ids = []
    for foto in indice.fotos:
        if foto.conjunto != TREINO:
            continue
        grades = [g for g in foto.grades if g.fator == FATOR_NATIVO]
        if not grades:
            raise ValueError(f"A foto {foto.foto} não tem a grade nativa.")
        nome = nome_da_foto(foto.foto)
        ids.extend(id_do_tile(nome, x, y) for y in grades[0].ys for x in grades[0].xs)
    if len(set(ids)) != len(ids):
        raise ValueError("Dois tiles do treino têm o mesmo identificador.")
    return tuple(ids)


def separar_por_fissura(
    ids: Sequence[str], tem_fissura: Mapping[str, bool]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Separa os tiles em com fissura e vazios (A72, item 5).

    Returns:
        (com fissura, vazios), cada um na ordem de ``ids``.

    Raises:
        ValueError: Se algum tile não tiver sido classificado.
    """
    faltando = [i for i in ids if i not in tem_fissura]
    if faltando:
        raise ValueError(
            f"{len(faltando)} tiles sem classificação, como {faltando[0]}."
        )
    com = tuple(i for i in ids if tem_fissura[i])
    vazios = tuple(i for i in ids if not tem_fissura[i])
    return com, vazios


def aumentos_do_lote(
    seed: int,
    epoca: int,
    lote: int,
    n_tiles: int,
    proposito: int,
    orientacoes: int,
    faixa_brilho: tuple[float, float],
    faixa_contraste: tuple[float, float],
) -> tuple[Aumento, ...]:
    """Sorteia o aumento de cada posição de um lote, pela coordenada (A76).

    Args:
        seed: Semente do treino.
        epoca: Época, contada a partir de 1.
        lote: Lote da época, contado a partir de 0.
        n_tiles: Tiles do lote.
        proposito: Código do aumento em ``REGRAS.propositos_semente``.
        orientacoes: ``REGRAS.orientacoes_aumento``.
        faixa_brilho: ``REGRAS.faixa_brilho``.
        faixa_contraste: ``REGRAS.faixa_contraste``.

    Returns:
        Um aumento por posição, da posição 0 em diante.

    Raises:
        ValueError: Se a época for menor que 1, o lote negativo ou o lote
            vazio.
    """
    if epoca < 1 or lote < 0 or n_tiles < 1:
        raise ValueError("Época desde 1, lote desde 0 e pelo menos um tile.")
    return tuple(
        sortear_aumento(
            gerador_por_coordenada(seed, proposito, epoca, lote, posicao),
            orientacoes,
            faixa_brilho,
            faixa_contraste,
        )
        for posicao in range(n_tiles)
    )


def montar_lote(
    tiles: Sequence[tuple[np.ndarray, np.ndarray]], aumentos: Sequence[Aumento]
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica o aumento a cada tile e empilha o lote.

    Args:
        tiles: Pares (imagem RGB uint8 (H, W, 3), máscara booleana (H, W)).
        aumentos: Um aumento por tile, na mesma ordem.

    Returns:
        Imagens (N, 3, H, W) em [0, 1] e máscaras (N, 1, H, W) em {0, 1},
        ambas em float32.

    Raises:
        ValueError: Se o lote for vazio, os aumentos não forem um por tile,
            ou algum tile tiver tipo ou formato diferente dos outros.
    """
    if not tiles or len(tiles) != len(aumentos):
        raise ValueError("O lote precisa de tiles e de um aumento por tile.")
    formato = tiles[0][0].shape
    imagens, mascaras = [], []
    for (imagem, mascara), aumento in zip(tiles, aumentos, strict=True):
        if imagem.dtype != np.uint8 or imagem.shape != formato:
            raise ValueError("As imagens do lote devem ser uint8 e do mesmo formato.")
        aumentada, mascara_aumentada = aplicar_aumento(
            imagem.astype(np.float32) / MAXIMO_UINT8, mascara, aumento
        )
        imagens.append(np.transpose(aumentada, (2, 0, 1)))
        mascaras.append(mascara_aumentada[np.newaxis])
    return np.stack(imagens).astype(np.float32), np.stack(mascaras).astype(np.float32)
