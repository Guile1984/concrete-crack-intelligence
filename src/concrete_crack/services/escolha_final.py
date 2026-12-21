"""O serviço da escolha final do S1 (passo 11a, A77, item 4).

Mede cada candidato em todas as fotos de validação, foto por foto, com o
cache como memória entre execuções: uma foto já avaliada com um candidato não
é refeita, e a rede de um candidato só é montada se faltar alguma foto dele.
A conta de cada foto e o resumo são do domínio; o serviço só ordena o
trabalho.
"""

from collections.abc import Callable, Sequence

import numpy as np

from ..domain.agregacao import ImagemAvaliada
from ..domain.candidatos import Candidato
from ..domain.escolha_final import MedidaCandidato, avaliar_mapa, medir_candidato
from ..ports.escolha_final import CacheAvaliacoes, FabricaSegmentadores
from ..ports.segmentador import Segmentador

# Uma foto: o identificador e a função que devolve (imagem, gabarito).
FotoEscolha = tuple[str, Callable[[], tuple[np.ndarray, np.ndarray]]]

# Chamada a cada foto: época do candidato, fotos feitas, total, se veio do cache.
Progresso = Callable[[int, int, int, bool], None]


def medir_finalistas(
    candidatos: Sequence[Candidato],
    fotos: Sequence[FotoEscolha],
    fabrica: FabricaSegmentadores,
    cache: CacheAvaliacoes,
    limiares: Sequence[float],
    metodo_esqueleto: str,
    progresso: Progresso | None = None,
) -> tuple[MedidaCandidato, ...]:
    """Mede os candidatos, um por vez, com o cache.

    Args:
        candidatos: O top do treino.
        fotos: As fotos de validação, na ordem do split.
        fabrica: Monta o segmentador de cada candidato.
        cache: As avaliações já feitas.
        limiares: ``REGRAS.limiares_frangi``.
        metodo_esqueleto: ``REGRAS.metodo_esqueleto``.
        progresso: Chamado depois de cada foto.

    Returns:
        A medida de cada candidato, na ordem recebida.

    Raises:
        ValueError: Sem candidatos ou fotos, com fotos repetidas, ou se o
            cache devolver avaliações de outra foto ou de outra grade.
    """
    if not candidatos:
        raise ValueError("A escolha precisa de candidatos e de fotos.")
    return tuple(
        medir_candidato(
            candidato,
            avaliar_fotos(
                candidato, fotos, fabrica, cache, limiares, metodo_esqueleto, progresso
            ),
            limiares,
        )
        for candidato in candidatos
    )


def avaliar_fotos(
    candidato: Candidato,
    fotos: Sequence[FotoEscolha],
    fabrica: FabricaSegmentadores,
    cache: CacheAvaliacoes,
    limiares: Sequence[float],
    metodo_esqueleto: str,
    progresso: Progresso | None = None,
) -> tuple[tuple[ImagemAvaliada, ...], ...]:
    """Avalia um candidato em todas as fotos, com o cache, uma foto por vez.

    Também usado no teste de subajuste da análise de erros (A84, item 5).

    Returns:
        Para cada foto, na ordem recebida, a saída de ``avaliar_mapa``.

    Raises:
        ValueError: Sem fotos, com fotos repetidas, ou se o cache devolver
            avaliações de outra foto ou de outra grade.
    """
    if not fotos:
        raise ValueError("A escolha precisa de candidatos e de fotos.")
    nomes = [foto for foto, _ in fotos]
    if len(set(nomes)) != len(nomes):
        raise ValueError("Cada foto deve aparecer uma única vez.")
    segmentador: Segmentador | None = None
    avaliadas_por_foto = []
    for feitas, (foto, carregar) in enumerate(fotos, start=1):
        avaliadas = cache.ler(candidato.epoca, foto)
        do_cache = avaliadas is not None
        if avaliadas is None:
            if segmentador is None:
                segmentador = fabrica.segmentador(candidato)
            imagem, gabarito = carregar()
            avaliadas = avaliar_mapa(
                foto,
                segmentador.mapear(imagem),
                gabarito,
                limiares,
                metodo_esqueleto,
            )
            cache.gravar(candidato.epoca, foto, avaliadas)
        _conferir_do_cache(avaliadas, foto, len(limiares))
        avaliadas_por_foto.append(avaliadas)
        if progresso is not None:
            progresso(candidato.epoca, feitas, len(fotos), do_cache)
    return tuple(avaliadas_por_foto)


def _conferir_do_cache(
    avaliadas: tuple[ImagemAvaliada, ...], foto: str, n_limiares: int
) -> None:
    if len(avaliadas) != n_limiares or any(a.imagem != foto for a in avaliadas):
        raise ValueError(
            f"O cache da foto {foto} não é desta foto ou desta grade de limiares."
        )
