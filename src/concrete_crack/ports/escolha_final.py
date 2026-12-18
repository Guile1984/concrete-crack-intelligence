"""Os ports da escolha final do S1 (passo 11a, A77, item 4).

A escolha mede 3 candidatos em 69 fotos, horas de CPU (passo 11a, decisão 2).
O cache guarda o que cada foto deu com cada candidato, para uma execução
interrompida recomeçar da foto seguinte; a fábrica põe os pesos de um
candidato numa rede e devolve o segmentador. A infraestrutura cumpre estes
contratos com JSON e torch; os testes do serviço, com dublês simples.
"""

from typing import Protocol, runtime_checkable

from ..domain.agregacao import ImagemAvaliada
from ..domain.candidatos import Candidato
from .segmentador import Segmentador


@runtime_checkable
class CacheAvaliacoes(Protocol):
    """As avaliações já feitas, por época do candidato e foto."""

    def ler(self, epoca: int, foto: str) -> tuple[ImagemAvaliada, ...] | None:
        """As avaliações guardadas da foto com o candidato, ou None."""
        ...

    def gravar(
        self, epoca: int, foto: str, avaliadas: tuple[ImagemAvaliada, ...]
    ) -> None:
        """Guarda as avaliações da foto com o candidato."""
        ...


@runtime_checkable
class FabricaSegmentadores(Protocol):
    """Monta o segmentador de um candidato, com os pesos conferidos."""

    def sha256(self, epoca: int) -> str:
        """O SHA-256 do arquivo do candidato, conferido contra o recibo."""
        ...

    def segmentador(self, candidato: Candidato) -> Segmentador:
        """O segmentador com os pesos do candidato."""
        ...
