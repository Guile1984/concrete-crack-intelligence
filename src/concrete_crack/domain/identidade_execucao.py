"""Identidade de uma execução de treino: o commit e o hash das regras (A77).

O ``last`` grava a identidade, e a retomada só continua se a identidade atual
for a mesma. O hash das regras é o SHA-256 de um JSON canônico de todos os
campos: chaves em ordem alfabética, separadores sem espaço, UTF-8 e sem NaN.
Assim, o mesmo conteúdo dá sempre o mesmo texto, e o mesmo texto, o mesmo
hash, qualquer que seja a ordem em que os campos foram declarados.

Funções puras, sem disco: quem chama monta o dicionário dos campos de
``REGRAS`` (o domínio não importa ``config``), e a infraestrutura lê o commit.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

_HEXADECIMAL = re.compile(r"[0-9a-f]+")
TAMANHO_COMMIT = 40
TAMANHO_SHA256 = 64


def texto_canonico(campos: Mapping[str, object]) -> str:
    """Escreve os campos num JSON canônico.

    Args:
        campos: Nome e valor de cada campo; tuplas viram listas.

    Returns:
        O JSON com as chaves em ordem alfabética e sem espaços.

    Raises:
        ValueError: Se algum valor for NaN ou infinito.
        TypeError: Se algum valor não tiver representação em JSON.
    """
    return json.dumps(
        campos,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def hash_das_regras(campos: Mapping[str, object]) -> str:
    """Calcula o SHA-256 do JSON canônico dos campos das regras.

    Args:
        campos: Todos os campos de ``REGRAS`` (``dataclasses.asdict``).

    Returns:
        O hash em 64 caracteres hexadecimais minúsculos.
    """
    return hashlib.sha256(texto_canonico(campos).encode("utf-8")).hexdigest()


def _conferir_hexadecimal(valor: str, tamanho: int, nome: str) -> None:
    """Recusa um texto que não seja hexadecimal minúsculo do tamanho dado."""
    if len(valor) != tamanho or not _HEXADECIMAL.fullmatch(valor):
        raise ValueError(
            f"O {nome} deve ter {tamanho} caracteres hexadecimais minúsculos."
        )


@dataclass(frozen=True, slots=True)
class IdentidadeExecucao:
    """O código e as regras com que um treino rodou.

    Attributes:
        commit: Hash completo do commit (40 caracteres).
        hash_regras: SHA-256 dos campos de ``REGRAS`` (64 caracteres).
    """

    commit: str
    hash_regras: str

    def __post_init__(self) -> None:
        """Recusa hashes em formato inválido."""
        _conferir_hexadecimal(self.commit, TAMANHO_COMMIT, "hash do commit")
        _conferir_hexadecimal(self.hash_regras, TAMANHO_SHA256, "hash das regras")


def conferir_retomada(gravada: IdentidadeExecucao, atual: IdentidadeExecucao) -> None:
    """Recusa retomar um treino com outro código ou outras regras (A77).

    Args:
        gravada: A identidade gravada no ``last``.
        atual: A identidade de agora.

    Raises:
        ValueError: Se o commit ou o hash das regras forem diferentes, com
            os dois valores encurtados na mensagem.
    """
    diferencas = []
    if gravada.commit != atual.commit:
        diferencas.append(
            f"o commit gravado é {gravada.commit[:12]} e o atual é {atual.commit[:12]}"
        )
    if gravada.hash_regras != atual.hash_regras:
        diferencas.append(
            f"o hash das regras gravado é {gravada.hash_regras[:12]} e o atual é "
            f"{atual.hash_regras[:12]}"
        )
    if diferencas:
        raise ValueError(
            "A retomada foi recusada: "
            + "; ".join(diferencas)
            + ". Volte ao código e às regras do treino, ou comece um treino novo."
        )
