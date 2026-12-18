"""O manifesto do ambiente de treino escolhido pela sonda (passo 10l, decisão 4).

Guarda a GPU escolhida pelo ``sonda-decidir``, a runtime do Colab em que as
duas sondas rodaram (A80, item 5) e o SHA-256 de cada sonda commitada, para a
origem da escolha ficar rastreável. É gravado uma única vez, com gravação
conferida; trocar de GPU ou de runtime exige uma sonda nova e um pré-registro,
nunca uma edição deste arquivo.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .gravacao_conferida import gravar_conferido

FORMATO = 1


@dataclass(frozen=True, slots=True)
class AmbienteTreino:
    """A GPU e a runtime que todo treino tem de usar.

    Attributes:
        gpu: "L4" ou "T4".
        runtime_colab: O ``COLAB_RELEASE_TAG`` das sondas.
        sha256_sondas: O SHA-256 de cada ``experiments/sonda_<gpu>.json``.
    """

    gpu: str
    runtime_colab: str
    sha256_sondas: Mapping[str, str]

    def __post_init__(self) -> None:
        """Recusa um manifesto incompleto."""
        if not self.gpu or not self.runtime_colab:
            raise ValueError("O ambiente precisa da GPU e da runtime.")
        if self.gpu not in self.sha256_sondas:
            raise ValueError("A GPU escolhida precisa ter a sonda dela no manifesto.")
        if not all(len(sha) == 64 for sha in self.sha256_sondas.values()):
            raise ValueError("Cada sonda precisa de um SHA-256 completo.")


def gravar_ambiente(ambiente: AmbienteTreino, destino: Path) -> None:
    """Grava o manifesto do ambiente, sem sobrescrever.

    Raises:
        FileExistsError: Se o manifesto já existir.
    """
    if destino.exists():
        raise FileExistsError(
            f"O manifesto {destino.name} já existe; trocar de ambiente exige uma "
            "sonda nova e um pré-registro."
        )
    dados = {
        "formato": FORMATO,
        "gpu": ambiente.gpu,
        "runtime_colab": ambiente.runtime_colab,
        "sha256_sondas": dict(sorted(ambiente.sha256_sondas.items())),
    }
    texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
    destino.parent.mkdir(parents=True, exist_ok=True)
    gravar_conferido(texto.encode("utf-8"), destino)


def ler_ambiente(caminho: Path) -> AmbienteTreino:
    """Lê e confere o manifesto do ambiente.

    Raises:
        FileNotFoundError: Se o manifesto não existir.
        ValueError: Se o formato for outro ou o conteúdo for inválido.
    """
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.pop("formato", None) != FORMATO:
        raise ValueError(f"O manifesto {caminho.name} não está no formato {FORMATO}.")
    return AmbienteTreino(**dados)
