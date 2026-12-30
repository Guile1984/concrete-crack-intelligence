"""Cabeçalho do registro de uma execução e o que cada status exige (A79).

O registro junta o plano (bloco A, desde "planejado"), o ambiente (bloco B,
desde "em execução"), o resultado (bloco C, em "concluído"), o motivo (nos
finais "falhou" e "abandonado") e o andamento da ``registro_execucao``. Os
campos seguem a seção 10.3 do prompt mestre ("Reprodutibilidade") e a seção
de registro da ARQUITETURA.

O plano leva a cópia de todos os campos de ``REGRAS`` e o hash deles; a
construção recalcula o hash sobre a cópia e recusa se não bater, o que
detecta um registro editado à mão. O resultado é conferido contra a escolha
final dos finalistas (A77): melhor época, limiar e discordância de ordem não
podem ser digitados à parte. Funções puras: a gravação fica na
infraestrutura.
"""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from .candidatos import Finalista, escolher_final
from .identidade_execucao import hash_das_regras
from .registro_execucao import (
    ABANDONADO,
    CONCLUIDO,
    EM_EXECUCAO,
    FALHOU,
    PLANEJADO,
    Andamento,
)

_ID = re.compile(r"[a-z0-9_]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
PRECISOES = frozenset({"bfloat16", "float16", "float32"})


def _exigir_texto(valor: str, nome: str) -> None:
    if not valor.strip():
        raise ValueError(f"O campo {nome} não pode ficar vazio.")


def _exigir_sha256(valor: str, nome: str) -> None:
    if not _SHA256.fullmatch(valor):
        raise ValueError(f"O {nome} deve ter 64 caracteres hexadecimais minúsculos.")


def _momento(valor: str, nome: str) -> datetime:
    try:
        momento = datetime.fromisoformat(valor)
    except ValueError as erro:
        raise ValueError(f"O campo {nome} deve ser data e hora ISO 8601.") from erro
    if momento.tzinfo is None:
        raise ValueError(f"O campo {nome} deve trazer o fuso horário.")
    return momento


@dataclass(frozen=True, slots=True)
class Plano:
    """Bloco A: o que se vai testar, commitado antes de rodar.

    Attributes:
        experiment_id: Identificador, igual ao nome do arquivo.
        hipotese: O que a execução quer mostrar.
        variavel_alterada: O que muda em relação à referência.
        execucao_referencia: O ``experiment_id`` comparado.
        fonte_id: O dataset (por exemplo ccsd).
        versao_dataset: A versão declarada na ficha de procedência.
        sha256_manifesto: Hash do manifesto dos dados.
        sha256_split: Hash do split.
        seed: A semente da execução.
        regras: Cópia de todos os campos de ``REGRAS``.
        hash_regras: SHA-256 do texto canônico da cópia.
        escala: Fator de redução da foto no treino; 1 é a nativa. Os registros
            da versão 1 das regras não têm o campo, e valem 1 (A105).
    """

    experiment_id: str
    hipotese: str
    variavel_alterada: str
    execucao_referencia: str
    fonte_id: str
    versao_dataset: str
    sha256_manifesto: str
    sha256_split: str
    seed: int
    regras: Mapping[str, object]
    hash_regras: str
    escala: int = 1

    def __post_init__(self) -> None:
        """Recusa um plano incompleto ou com o hash das regras errado."""
        if not _ID.fullmatch(self.experiment_id):
            raise ValueError("O experiment_id só pode ter minúsculas, dígitos e _.")
        for nome in (
            "hipotese",
            "variavel_alterada",
            "execucao_referencia",
            "fonte_id",
            "versao_dataset",
        ):
            _exigir_texto(getattr(self, nome), nome)
        _exigir_sha256(self.sha256_manifesto, "hash do manifesto")
        _exigir_sha256(self.sha256_split, "hash do split")
        if not 1 <= self.seed < 2**32:
            raise ValueError("A seed deve estar entre 1 e 2³² − 1.")
        if not self.regras:
            raise ValueError("O plano deve trazer a cópia das regras.")
        if hash_das_regras(self.regras) != self.hash_regras:
            raise ValueError(
                "O hash das regras não confere com a cópia das regras: o registro "
                "foi editado à mão ou as regras não são as da execução."
            )
        permitidas = tuple(self.regras.get("escalas_treino", (1,)))
        if type(self.escala) is not int or self.escala not in permitidas:
            raise ValueError(
                f"A escala {self.escala!r} não é uma das permitidas pelas regras do "
                f"plano: {permitidas}."
            )


@dataclass(frozen=True, slots=True)
class Ambiente:
    """Bloco B: onde e com que código a execução rodou.

    Attributes:
        commit: Hash completo do commit.
        alteracoes_nao_commitadas: Sempre False: a pasta suja é recusada.
        precisao: A precisão do autocast efetivamente usada.
        modo_deterministico: Se o modo determinístico estava ligado.
        gpu: A GPU verificada antes do treino.
        unidades_antes: Saldo de unidades de computação antes.
        versoes: Versões das bibliotecas (nome → versão).
        runtime_colab: Versão da runtime do Colab.
        inicio: Data e hora do início (ISO 8601, com fuso).
    """

    commit: str
    alteracoes_nao_commitadas: bool
    precisao: str
    modo_deterministico: bool
    gpu: str
    unidades_antes: float
    versoes: Mapping[str, str]
    runtime_colab: str
    inicio: str

    def __post_init__(self) -> None:
        """Recusa um ambiente incompleto ou com código fora do commit."""
        if not _COMMIT.fullmatch(self.commit):
            raise ValueError("O commit deve ter 40 caracteres hexadecimais.")
        if self.alteracoes_nao_commitadas:
            raise ValueError("Uma execução com alterações não commitadas é recusada.")
        if self.precisao not in PRECISOES:
            raise ValueError("A precisão deve ser bfloat16, float16 ou float32.")
        _exigir_texto(self.gpu, "gpu")
        _exigir_texto(self.runtime_colab, "runtime_colab")
        if not math.isfinite(self.unidades_antes) or self.unidades_antes < 0:
            raise ValueError("O saldo de unidades deve ser um número não negativo.")
        if not self.versoes:
            raise ValueError("As versões das bibliotecas são obrigatórias.")
        _momento(self.inicio, "inicio")


@dataclass(frozen=True, slots=True)
class AmbienteEscolha:
    """Onde e com que código a escolha final mediu os finalistas (A90).

    A escolha roda no computador local, e não no Colab do bloco B; por isso
    tem o seu próprio ambiente (A62, item 3; A79, item 1).

    Attributes:
        commit: Hash completo do commit em que o repositório estava, com
            ``src/`` sem mudanças por commitar.
        arvore_src: O hash do Git para o conteúdo de ``src/`` nesse commit,
            que só muda se o código mudar (A96).
        precisao: A precisão da previsão.
        sobreposicao: A sobreposição dos tiles, em fração do lado.
        versoes: Versões das bibliotecas (nome → versão), com o scikit-image.
    """

    commit: str
    arvore_src: str
    precisao: str
    sobreposicao: float
    versoes: Mapping[str, str]

    def __post_init__(self) -> None:
        """Recusa um ambiente incompleto."""
        if not _COMMIT.fullmatch(self.commit):
            raise ValueError("O commit deve ter 40 caracteres hexadecimais.")
        if not _COMMIT.fullmatch(self.arvore_src):
            raise ValueError("A árvore de src/ deve ter 40 caracteres hexadecimais.")
        if self.precisao not in PRECISOES:
            raise ValueError("A precisão deve ser bfloat16, float16 ou float32.")
        if not 0 <= self.sobreposicao < 1:
            raise ValueError("A sobreposição deve ficar em [0, 1).")
        if "scikit-image" not in self.versoes:
            raise ValueError("A versão do scikit-image é obrigatória (A62).")


@dataclass(frozen=True, slots=True)
class Resultado:
    """Bloco C: o que a execução entregou.

    Attributes:
        fim: Data e hora do fim (ISO 8601, com fuso).
        unidades_depois: Saldo de unidades de computação depois.
        melhor_epoca: A época do checkpoint escolhido.
        limiar: O limiar desse checkpoint.
        finalistas: Os candidatos com o clDice de cada um.
        ordem_difere: Se a ordem pelo clDice difere da ordem pelo Dice.
        hashes_checkpoints: Arquivo → SHA-256, dos recibos.
        observacoes: Texto livre; pode ficar vazio.
        ambiente_escolha: Onde os finalistas foram medidos (A90); None só nos
            registros do S1, anteriores a ele.
    """

    fim: str
    unidades_depois: float
    melhor_epoca: int
    limiar: float
    finalistas: tuple[Finalista, ...]
    ordem_difere: bool
    hashes_checkpoints: Mapping[str, str]
    observacoes: str
    ambiente_escolha: AmbienteEscolha | None = None

    def __post_init__(self) -> None:
        """Recusa um resultado que não seja o da escolha final dos finalistas."""
        _momento(self.fim, "fim")
        if not math.isfinite(self.unidades_depois) or self.unidades_depois < 0:
            raise ValueError("O saldo de unidades deve ser um número não negativo.")
        escolha = escolher_final(self.finalistas)
        vencedor = escolha.vencedor.candidato
        if (
            self.melhor_epoca != vencedor.epoca
            or self.limiar != vencedor.limiar
            or self.ordem_difere != escolha.ordem_difere
        ):
            raise ValueError(
                "Melhor época, limiar e ordem devem ser os da escolha final dos "
                f"finalistas (época {vencedor.epoca}, limiar {vencedor.limiar})."
            )
        if self.finalistas[0].completo != (self.ambiente_escolha is not None):
            raise ValueError(
                "O ambiente da escolha e os campos novos dos finalistas vêm "
                "juntos (A90)."
            )
        if not self.hashes_checkpoints:
            raise ValueError("Os hashes dos checkpoints são obrigatórios.")
        for arquivo, sha256 in self.hashes_checkpoints.items():
            _exigir_sha256(sha256, f"hash de {arquivo}")


@dataclass(frozen=True, slots=True)
class RegistroExecucao:
    """O registro inteiro de uma execução.

    Attributes:
        plano: Bloco A.
        andamento: Status, linhas por época e retomadas.
        ambiente: Bloco B, ou None antes de começar.
        resultado: Bloco C, ou None antes de concluir.
        motivo: Por que falhou ou foi abandonado; None nos outros status.
    """

    plano: Plano
    andamento: Andamento
    ambiente: Ambiente | None = None
    resultado: Resultado | None = None
    motivo: str | None = None


def conferir_completude(registro: RegistroExecucao) -> None:
    """Exige de cada status os blocos da decisão 1 do passo 8c.

    Raises:
        ValueError: Se faltar um bloco exigido, sobrar um que o status não
            admite, ou as épocas não baterem com o status.
    """
    status = registro.andamento.status
    tem_ambiente = registro.ambiente is not None
    tem_resultado = registro.resultado is not None
    tem_motivo = registro.motivo is not None
    if tem_motivo:
        _exigir_texto(registro.motivo or "", "motivo")
    n_epocas = int(str(registro.plano.regras["n_epocas"]))
    if status == PLANEJADO:
        if tem_ambiente or tem_resultado or tem_motivo or registro.andamento.epocas:
            raise ValueError("Um registro planejado só tem o plano.")
    elif status == EM_EXECUCAO:
        if not tem_ambiente or tem_resultado or tem_motivo:
            raise ValueError("Em execução, exige-se o ambiente, sem resultado.")
    elif status == CONCLUIDO:
        if not (tem_ambiente and tem_resultado) or tem_motivo:
            raise ValueError("Concluído exige ambiente e resultado, sem motivo.")
        if len(registro.andamento.epocas) != n_epocas:
            raise ValueError(f"Concluído exige as {n_epocas} épocas.")
    elif status == FALHOU:
        if not tem_ambiente or not tem_motivo:
            raise ValueError("Falhou exige o ambiente e o motivo.")
    elif status == ABANDONADO:
        if not tem_motivo:
            raise ValueError("Abandonado exige o motivo.")
    else:
        raise ValueError(f"Status desconhecido: {status}.")


def duracao_epocas_s(registro: RegistroExecucao) -> float:
    """Tempo de computação útil: treino e validação das linhas que ficaram."""
    return sum(
        linha.segundos_treino + linha.segundos_validacao
        for linha in registro.andamento.epocas
    )


def duracao_parede_s(registro: RegistroExecucao) -> float | None:
    """Tempo de parede, do início ao fim, com quedas e esperas; None sem fim."""
    if registro.ambiente is None or registro.resultado is None:
        return None
    inicio = _momento(registro.ambiente.inicio, "inicio")
    fim = _momento(registro.resultado.fim, "fim")
    return (fim - inicio).total_seconds()
