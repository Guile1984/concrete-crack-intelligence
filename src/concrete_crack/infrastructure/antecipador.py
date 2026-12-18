"""Leitura antecipada em paralelo dos lotes do treino (A80, A81; passo 10p).

Cumpre o port ``Antecipador`` com um ``ThreadPoolExecutor``: até
``adiantados`` itens ficam em preparação ao mesmo tempo, por ``leitores``
threads, e os resultados saem na ordem dos itens, nunca na ordem em que
terminam. Threads, e não processos: o Pillow solta o GIL enquanto decodifica
o PNG, e os lotes prontos (cerca de 33 MB cada) não precisam ser copiados
entre processos. Um erro num item aparece quando o resultado dele é pedido,
e os itens já encomendados que ainda não começaram são cancelados.
"""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

FATOR_ADIANTADOS = 2


class AntecipadorThreads:
    """Prepara itens adiante em threads e os entrega na ordem."""

    def __init__(self, leitores: int, adiantados: int | None = None) -> None:
        """Guarda o paralelismo.

        Args:
            leitores: Threads que preparam ao mesmo tempo.
            adiantados: Itens em preparação, no máximo; None usa 2 × leitores.

        Raises:
            ValueError: Se algum dos dois for menor que 1.
        """
        adiantados = FATOR_ADIANTADOS * leitores if adiantados is None else adiantados
        if leitores < 1 or adiantados < 1:
            raise ValueError("Leitores e adiantados devem ser pelo menos 1.")
        self.leitores = leitores
        self.adiantados = adiantados

    def mapear(self, funcao: Callable[[T], R], itens: Iterable[T]) -> Iterator[R]:
        """Os resultados de ``funcao`` sobre ``itens``, na ordem dos itens."""
        restantes = iter(itens)
        with ThreadPoolExecutor(
            max_workers=self.leitores, thread_name_prefix="leitor"
        ) as pool:
            pendentes: deque[Future[R]] = deque()
            try:
                for item in restantes:
                    pendentes.append(pool.submit(funcao, item))
                    if len(pendentes) == self.adiantados:
                        break
                while pendentes:
                    resultado = pendentes.popleft().result()
                    for item in restantes:
                        pendentes.append(pool.submit(funcao, item))
                        break
                    yield resultado
            finally:
                for futuro in pendentes:
                    futuro.cancel()
