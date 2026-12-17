"""Os ports do serviço da sonda (Sprint 3c, commit 10.3b, A80).

A sonda precisa de redes novas a cada corrida, todas a partir dos mesmos
pesos iniciais, e de três coisas que o treino não pede: o hash de todos os
tensores, a exportação do estado para a retomada em memória (passo 10e,
decisão 3) e a liberação da memória entre corridas (decisão 2). A
infraestrutura cumpre estes contratos com torch; os testes do serviço, com
dublês simples.
"""

from typing import Protocol, runtime_checkable

from .segmentador import Segmentador
from .treino import ExecutorPassos


@runtime_checkable
class ExecutorSonda(ExecutorPassos, Protocol):
    """Um executor de passos que também se mede, se exporta e se libera."""

    def hash_pesos(self) -> str:
        """SHA-256 de todos os tensores da rede, parâmetros e buffers."""
        ...

    def exportar_estado(self) -> bytes:
        """O estado da rede, do otimizador, do GradScaler e dos geradores."""
        ...

    def importar_estado(self, estado: bytes) -> None:
        """Carrega um estado exportado por outro executor."""
        ...

    def liberar(self) -> None:
        """Solta a rede e devolve a memória da GPU; depois disso, não treina."""
        ...


@runtime_checkable
class FabricaSonda(Protocol):
    """Cria redes novas, todas a partir dos mesmos pesos iniciais."""

    def executor(self, precisao: str, deterministico: bool) -> ExecutorSonda:
        """Um executor novo, com o modo determinístico ligado ou desligado."""
        ...

    def segmentador(self, precisao: str) -> Segmentador:
        """Um segmentador novo, como o da validação de cada época."""
        ...
