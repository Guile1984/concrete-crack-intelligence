"""Checkpoints do treino: o ``last`` para retomar e os candidatos (A77).

O ``last`` guarda tudo o que influencia o próximo passo, para a retomada
continuar bit a bit o treino interrompido: modelo (parâmetros e buffers),
AdamW, GradScaler (só na T4), geradores globais do torch, época, passo
global, semente, precisão, identidade (commit e hash das regras) e o top de
candidatos. É serializado na memória e gravado pela gravação conferida, nas
vagas alternadas com recibo. A retomada confere a identidade e a precisão
antes de tocar em qualquer objeto.

Os candidatos guardam só os pesos, a época, o Dice e o limiar. No fim de
cada época, o laço de treino grava o candidato que entrou e depois o ``last``
com o top novo; o que saiu só é apagado quando nenhuma vaga do ``last`` ainda
o cita (A88). A retomada usa o ``last`` mais novo cujo top tem todos os
arquivos, apaga os mais novos que ficaram incompletos, para a próxima
gravação não cair em cima do bom, e a faxina apaga os candidatos fora do top.
"""

import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from ..domain.candidatos import Candidato
from ..domain.identidade_execucao import IdentidadeExecucao, conferir_retomada
from .gravacao_conferida import (
    SUFIXO_PARCIAL,
    apagar_com_recibo,
    escolher_vaga,
    gravar_com_recibo,
    ler_conferido,
    validas_da_mais_nova,
)

_NOME_CANDIDATO = re.compile(r"candidato_e(\d+)\.")


@dataclass(frozen=True, slots=True)
class PontoRetomada:
    """Onde o treino está, além dos objetos do torch.

    Attributes:
        epoca: Última época concluída, contada a partir de 1.
        passo: Passo global seguinte, o que a programação da taxa recebe.
        seed: Semente do treino.
        candidatos: O top de candidatos depois da época.
    """

    epoca: int
    passo: int
    seed: int
    candidatos: tuple[Candidato, ...]


def serializar(estado: dict) -> bytes:
    """Serializa um estado com ``torch.save`` na memória."""
    buffer = io.BytesIO()
    torch.save(estado, buffer)
    return buffer.getvalue()


def desserializar(dados: bytes) -> dict:
    """Lê um estado só com tensores e tipos simples, na CPU."""
    return torch.load(io.BytesIO(dados), map_location="cpu", weights_only=True)


class GuardaCheckpoints:
    """Os arquivos de checkpoint de um treino, numa pasta."""

    def __init__(self, pasta: Path, copias: int) -> None:
        """Prepara a pasta.

        Args:
            pasta: Pasta do treino; é criada se não existir.
            copias: Vagas do ``last`` (``REGRAS.copias_last``).

        Raises:
            ValueError: Se o número de cópias não for positivo.
        """
        if copias < 1:
            raise ValueError("O número de cópias do last deve ser positivo.")
        self.pasta = pasta
        self.copias = copias
        pasta.mkdir(parents=True, exist_ok=True)

    def vagas(self) -> list[Path]:
        """As vagas do ``last``: ``last_1.pt`` a ``last_<copias>.pt``."""
        return [self.pasta / f"last_{i}.pt" for i in range(1, self.copias + 1)]

    def caminho_candidato(self, epoca: int) -> Path:
        """O arquivo do candidato de uma época."""
        return self.pasta / f"candidato_e{epoca:02d}.pt"

    def gravar_last(
        self,
        modelo: nn.Module,
        otimizador: torch.optim.Optimizer,
        escalador: torch.amp.GradScaler | None,
        ponto: PontoRetomada,
        identidade: IdentidadeExecucao,
        precisao: str,
    ) -> Path:
        """Grava o ``last`` na vaga certa e devolve a vaga usada.

        Args:
            modelo: A rede.
            otimizador: O AdamW.
            escalador: O GradScaler na T4; None sem ele.
            ponto: Época, passo, semente e top de candidatos.
            identidade: Commit e hash das regras.
            precisao: A precisão do autocast do treino.

        Returns:
            A vaga em que o ``last`` foi gravado.

        Raises:
            OSError: Se a releitura não conferir.
        """
        estado = {
            "modelo": modelo.state_dict(),
            "otimizador": otimizador.state_dict(),
            "escalador": None if escalador is None else escalador.state_dict(),
            "gerador_cpu": torch.get_rng_state(),
            "geradores_cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
            "epoca": ponto.epoca,
            "passo": ponto.passo,
            "seed": ponto.seed,
            "precisao": precisao,
            "candidatos": [[c.epoca, c.dice, c.limiar] for c in ponto.candidatos],
            "commit": identidade.commit,
            "hash_regras": identidade.hash_regras,
        }
        vaga = escolher_vaga(self.vagas())
        gravar_com_recibo(serializar(estado), vaga, ponto.epoca)
        return vaga

    def _last_completo(
        self, identidade: IdentidadeExecucao, precisao: str
    ) -> tuple[dict, tuple[Candidato, ...], list[Path]] | None:
        """O ``last`` válido mais novo cujo top tem todos os arquivos (A88).

        Um ``last`` pode chegar ao Drive sem o arquivo de um dos candidatos
        que ele cita; nesse caso, vale o anterior, que perde uma época. Só lê:
        nada é apagado nem restaurado aqui.

        Returns:
            O estado, o top dele e as vagas mais novas que ficaram
            incompletas; None se não houver ``last`` válido.

        Raises:
            ValueError: Se a identidade ou a precisão forem outras.
            RuntimeError: Se nenhum ``last`` válido tiver o top completo.
        """
        incompletos: list[Path] = []
        faltas: list[str] = []
        for conferido in validas_da_mais_nova(self.vagas()):
            estado = desserializar(conferido.dados)
            conferir_retomada(
                IdentidadeExecucao(estado["commit"], estado["hash_regras"]), identidade
            )
            if estado["precisao"] != precisao:
                raise ValueError(
                    f"A retomada foi recusada: o treino rodou em "
                    f"{estado['precisao']} e agora a precisão é {precisao}. "
                    "Retome numa GPU do mesmo tipo."
                )
            top = tuple(
                Candidato(epoca=int(e), dice=float(d), limiar=float(lim))
                for e, d, lim in estado["candidatos"]
            )
            sem_arquivo = [
                c.epoca
                for c in top
                if ler_conferido(self.caminho_candidato(c.epoca)) is None
            ]
            if not sem_arquivo:
                return estado, top, incompletos
            incompletos.append(conferido.caminho)
            faltas.append(f"o da época {conferido.recibo.epoca} cita {sem_arquivo}")
        if not incompletos:
            return None
        raise RuntimeError(
            "Nenhum last tem os arquivos de todos os candidatos que cita: "
            + "; ".join(faltas)
            + ". Nada foi apagado."
        )

    def retomar(
        self,
        modelo: nn.Module,
        otimizador: torch.optim.Optimizer,
        escalador: torch.amp.GradScaler | None,
        identidade: IdentidadeExecucao,
        precisao: str,
    ) -> PontoRetomada | None:
        """Restaura nos objetos o ``last`` mais novo com o top completo, se houver.

        A identidade e a precisão são conferidas antes de qualquer objeto ser
        tocado. Depois saem as vagas mais novas e incompletas, e vem a faxina
        dos candidatos.

        Args:
            modelo: A rede, que recebe os pesos e os buffers.
            otimizador: O AdamW, que recebe o estado.
            escalador: O GradScaler na T4; None sem ele.
            identidade: A identidade de agora.
            precisao: A precisão do autocast de agora.

        Returns:
            O ponto de retomada, ou None se não houver ``last`` válido.

        Raises:
            ValueError: Se o commit, o hash das regras ou a precisão forem
                diferentes dos gravados.
            RuntimeError: Se nenhum ``last`` tiver os arquivos de todo o top
                dele, sem apagar nada, ou se os pesos não corresponderem ao
                modelo.
        """
        escolhido = self._last_completo(identidade, precisao)
        if escolhido is None:
            return None
        estado, candidatos, incompletos = escolhido
        modelo.load_state_dict(estado["modelo"], strict=True)
        otimizador.load_state_dict(estado["otimizador"])
        if escalador is not None:
            escalador.load_state_dict(estado["escalador"])
        torch.set_rng_state(estado["gerador_cpu"])
        if estado["geradores_cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(estado["geradores_cuda"])
        for vaga in incompletos:
            apagar_com_recibo(vaga)
        self.faxina_candidatos(candidatos)
        return PontoRetomada(
            epoca=int(estado["epoca"]),
            passo=int(estado["passo"]),
            seed=int(estado["seed"]),
            candidatos=candidatos,
        )

    def gravar_candidato(self, modelo: nn.Module, candidato: Candidato) -> Path:
        """Grava os pesos de um candidato, com o recibo.

        Returns:
            O arquivo do candidato.
        """
        estado = {
            "modelo": modelo.state_dict(),
            "epoca": candidato.epoca,
            "dice": candidato.dice,
            "limiar": candidato.limiar,
        }
        destino = self.caminho_candidato(candidato.epoca)
        gravar_com_recibo(serializar(estado), destino, candidato.epoca)
        return destino

    def apagar_candidato(self, epoca: int) -> None:
        """Apaga o candidato de uma época, se existir."""
        apagar_com_recibo(self.caminho_candidato(epoca))

    def carregar_candidato(self, epoca: int, modelo: nn.Module) -> Candidato:
        """Põe no modelo os pesos de um candidato conferido.

        Returns:
            O candidato, com época, Dice e limiar.

        Raises:
            FileNotFoundError: Se o candidato faltar ou não conferir.
        """
        conferido = ler_conferido(self.caminho_candidato(epoca))
        if conferido is None:
            raise FileNotFoundError(
                f"O candidato da época {epoca} falta ou não confere com o recibo."
            )
        estado = desserializar(conferido.dados)
        modelo.load_state_dict(estado["modelo"], strict=True)
        return Candidato(
            epoca=int(estado["epoca"]),
            dice=float(estado["dice"]),
            limiar=float(estado["limiar"]),
        )

    def faxina_candidatos(self, top: Sequence[Candidato]) -> None:
        """Apaga candidatos fora do top e sobras parciais; exige o top válido.

        Raises:
            RuntimeError: Se um candidato do top faltar ou não conferir.
        """
        manter = {candidato.epoca for candidato in top}
        for caminho in self.pasta.glob("candidato_e*"):
            achado = _NOME_CANDIDATO.match(caminho.name)
            if achado is None or int(achado.group(1)) not in manter:
                caminho.unlink(missing_ok=True)
        for sobra in self.pasta.glob(f"*{SUFIXO_PARCIAL}"):
            sobra.unlink(missing_ok=True)
        for candidato in top:
            if ler_conferido(self.caminho_candidato(candidato.epoca)) is None:
                raise RuntimeError(
                    f"O candidato da época {candidato.epoca} está no top do last, "
                    "mas o arquivo falta ou não confere com o recibo."
                )
