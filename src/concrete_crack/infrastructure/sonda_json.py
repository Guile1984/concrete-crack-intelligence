"""O JSON da sonda de uma GPU (Sprint 3c, commit 10.3b, A80).

Só medições, nenhuma decisão (passo 10e, decisão 5): a identidade da sessão,
o saldo e a taxa digitados, os tempos dos tiles e da classificação, a
validação em três partes e as cinco corridas, passo a passo. As decisões são
calculadas depois, no computador local, pelas regras do domínio. O arquivo é
gravado com gravação conferida e nunca sobrescrito: uma sonda repetida é uma
decisão humana, que começa apagando o arquivo anterior.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from ..domain.sonda import Corrida, MedicaoSonda
from .gravacao_conferida import gravar_conferido

FORMATO = 1


@dataclass(frozen=True, slots=True)
class RegistroSonda:
    """Tudo o que a parte 1 grava sobre uma GPU.

    Attributes:
        gpu: "L4" ou "T4".
        nome_gpu: O nome que o CUDA informa.
        memoria_total_bytes: Memória total da GPU.
        taxa_unidades_hora: Taxa mostrada pelo Colab, digitada.
        unidades_antes: Saldo antes da sessão, digitado.
        commit: O commit da sessão.
        hash_regras: O hash de ``REGRAS`` da sessão.
        runtime_colab: O ``COLAB_RELEASE_TAG``.
        versoes: Python, NumPy, Pillow, torch, torchvision, CUDA e cuDNN.
        inicio: Data e hora ISO 8601 do início.
        segundos_tiles: Geração e conferência dos tiles.
        tiles_regenerados: Se os tiles foram gerados nesta sessão.
        segundos_classificacao: Classificação dos tiles do treino.
        segundos_validacao_leitura: Ler e conferir as fotos de validação.
        segundos_validacao_previsao: O segmentador.
        segundos_validacao_metricas: As contagens por limiar.
        corridas: As cinco corridas, de "R1" a "R5".
    """

    gpu: str
    nome_gpu: str
    memoria_total_bytes: int
    taxa_unidades_hora: float
    unidades_antes: float
    commit: str
    hash_regras: str
    runtime_colab: str
    versoes: Mapping[str, str]
    inicio: str
    segundos_tiles: float
    tiles_regenerados: bool
    segundos_classificacao: float
    segundos_validacao_leitura: float
    segundos_validacao_previsao: float
    segundos_validacao_metricas: float
    corridas: Mapping[str, Corrida]

    def __post_init__(self) -> None:
        """Recusa um registro que não daria uma medição válida."""
        self.medicao()
        tempos = (
            self.segundos_classificacao,
            self.segundos_validacao_leitura,
            self.segundos_validacao_previsao,
            self.segundos_validacao_metricas,
            self.unidades_antes,
        )
        if not all(math.isfinite(t) and t >= 0 for t in tempos):
            raise ValueError("Tempos e saldo devem ser finitos e não negativos.")

    @property
    def segundos_validacao(self) -> float:
        """A validação inteira: leitura, previsão e métricas."""
        return (
            self.segundos_validacao_leitura
            + self.segundos_validacao_previsao
            + self.segundos_validacao_metricas
        )

    def medicao(self) -> MedicaoSonda:
        """A parte do registro que as regras do domínio usam."""
        return MedicaoSonda(
            gpu=self.gpu,
            memoria_total_bytes=self.memoria_total_bytes,
            taxa_unidades_hora=self.taxa_unidades_hora,
            segundos_tiles=self.segundos_tiles,
            segundos_validacao=self.segundos_validacao,
            corridas=self.corridas,
        )


def _corrida_em_dict(corrida: Corrida) -> dict:
    dados = asdict(corrida)
    dados["segundos_leitura"] = list(corrida.segundos_leitura)
    dados["segundos_gpu"] = list(corrida.segundos_gpu)
    return dados


def _corrida_de_dict(dados: Mapping) -> Corrida:
    return Corrida(
        precisao=dados["precisao"],
        deterministico=dados["deterministico"],
        segundos_leitura=tuple(dados["segundos_leitura"]),
        segundos_gpu=tuple(dados["segundos_gpu"]),
        pico_memoria_bytes=dados["pico_memoria_bytes"],
        passos_nao_finitos=dados["passos_nao_finitos"],
        hash_pesos=dados["hash_pesos"],
    )


def gravar_sonda(registro: RegistroSonda, destino: Path) -> None:
    """Grava o registro da sonda, sem sobrescrever.

    Raises:
        FileExistsError: Se o destino já existir.
        OSError: Se a releitura não conferir.
    """
    if destino.exists():
        raise FileExistsError(
            f"A sonda {destino.name} já existe; apague-a antes de repetir a medição."
        )
    dados = asdict(registro)
    dados["versoes"] = dict(registro.versoes)
    dados["corridas"] = {
        nome: _corrida_em_dict(corrida)
        for nome, corrida in sorted(registro.corridas.items())
    }
    texto = json.dumps({"formato": FORMATO, **dados}, ensure_ascii=False, indent=2)
    destino.parent.mkdir(parents=True, exist_ok=True)
    gravar_conferido((texto + "\n").encode("utf-8"), destino)


def ler_sonda(caminho: Path) -> RegistroSonda:
    """Lê e confere o registro da sonda.

    Raises:
        ValueError: Se o formato for outro ou o conteúdo for inválido.
    """
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.pop("formato", None) != FORMATO:
        raise ValueError(f"A sonda {caminho.name} não está no formato {FORMATO}.")
    dados["corridas"] = {
        nome: _corrida_de_dict(corrida) for nome, corrida in dados["corridas"].items()
    }
    return RegistroSonda(**dados)
