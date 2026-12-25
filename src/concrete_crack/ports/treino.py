"""Os ports do serviço de treino (Sprint 3b, peça 9).

O serviço de treino só conversa com estes contratos e com o ``Segmentador``:
quem treina um lote, quem lê os tiles, quem prepara os lotes adiante, quem
percorre as fotos de validação, quem guarda os checkpoints e quem grava o
registro. A infraestrutura os cumpre
com torch, Pillow e o disco; os testes do serviço, com dublês simples.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

import numpy as np

from ..domain.cabecalho_execucao import RegistroExecucao
from ..domain.candidatos import Candidato
from ..domain.estatisticas_epoca import Passo

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class Retomada:
    """O que o ``last`` devolve ao serviço, além dos objetos do torch.

    Attributes:
        epoca: Última época concluída, contada a partir de 1.
        passo: Passo global seguinte (os passos já dados).
        candidatos: O top de candidatos depois da época.
    """

    epoca: int
    passo: int
    candidatos: tuple[Candidato, ...]


@runtime_checkable
class ExecutorPassos(Protocol):
    """Treina lotes e informa a saúde e a memória da rede."""

    def treinar(
        self, imagens: np.ndarray, mascaras: np.ndarray, passo: int
    ) -> tuple[Passo, tuple[float, float]]:
        """Treina um lote no passo global; devolve o passo e (η dec., η enc.)."""
        ...

    def pesos_finitos(self) -> bool:
        """Se todos os parâmetros da rede são finitos."""
        ...

    def zerar_pico_memoria(self) -> None:
        """Começa a medir o pico de memória de novo."""
        ...

    def pico_memoria_bytes(self) -> int:
        """O pico de memória desde o último ``zerar_pico_memoria``."""
        ...


@runtime_checkable
class LeitorTiles(Protocol):
    """Lê os tiles do treino."""

    def ler_lote(self, ids: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Pares (imagem RGB uint8, máscara booleana), na ordem dos ids."""
        ...


@runtime_checkable
class Antecipador(Protocol):
    """Aplica uma função a uma sequência, devolvendo os resultados na ordem.

    Pode calcular itens adiante, em paralelo, desde que entregue cada
    resultado na posição do item de origem (passo 10p, decisão 1).
    """

    def mapear(self, funcao: Callable[[T], R], itens: Iterable[T]) -> Iterator[R]:
        """Os resultados de ``funcao`` sobre ``itens``, na ordem dos itens."""
        ...


@runtime_checkable
class FotosValidacao(Protocol):
    """Percorre as fotos de validação, uma por vez."""

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Pares (imagem RGB uint8 inteira, gabarito booleano), em ordem fixa."""
        ...


@runtime_checkable
class ArmazemCheckpoints(Protocol):
    """Guarda o ``last`` e os candidatos de um treino."""

    def retomar(self) -> Retomada | None:
        """Restaura o ``last`` mais novo com o top completo, se houver."""
        ...

    def gravar_last(self, retomada: Retomada) -> None:
        """Grava o ``last`` do fim de uma época."""
        ...

    def gravar_candidato(self, candidato: Candidato) -> None:
        """Grava os pesos atuais como candidato."""
        ...

    def apagar_candidato(self, epoca: int) -> None:
        """Apaga o candidato de uma época."""
        ...


@runtime_checkable
class GravadorRegistro(Protocol):
    """Grava o registro da execução."""

    def gravar(self, registro: RegistroExecucao) -> None:
        """Grava o registro inteiro, de forma atômica."""
        ...
