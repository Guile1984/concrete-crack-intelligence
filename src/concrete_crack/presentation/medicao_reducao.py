"""Continuidade das fissuras na máscara reduzida, só no treino (A98).

Uso, a partir da raiz do projeto::

    python -m concrete_crack.presentation.medicao_reducao ccsd

Para cada máscara do treino, reduz 2×, traz de volta ao binário com cada regra
pré-registrada, amplia de novo e compara com a original pelo clDice e pelo
Dice, na resolução nativa: é a nota de uma rede que copiasse a máscara
reduzida. Não é um teto: uma rede com scores intermediários nas bordas pode
acertar melhor a posição delas. A A56 mediu a área; esta mede o traçado.

Aplica o critério da A98 (item 3), escrito antes da medição, e grava
``reports/resolucao/continuidade_mascaras.json``. Não lê a validação nem o
teste.
"""

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path

from ..config.caminhos import caminho_split
from ..config.regras import REGRAS
from ..domain.metricas import (
    cldice_de_contagens,
    contar,
    contar_esqueletos,
    dice,
    esqueleto,
)
from ..domain.sobrevivencia import (
    MAIORIA,
    QUALQUER,
    escolher_regra,
    ida_e_volta,
    quartis,
)
from ..infrastructure.arquivos import sha256_do_arquivo
from .medicao_tiles import mascaras_do_treino

FORMATO = 1
INTERVALO_PROGRESSO = 10
GANHO_MINIMO_CLDICE = 0.005
"""O ganho mínimo da A97 e da A98; vai para a versão 2 das regras (passo 15g)."""


@dataclasses.dataclass(frozen=True, slots=True)
class LinhaReducao:
    """A ida e volta de uma máscara com as duas regras.

    Attributes:
        foto: A foto da máscara.
        cldice: clDice contra a máscara original, por regra.
        dice: Dice contra a máscara original, por regra.
    """

    foto: str
    cldice: dict[str, float]
    dice: dict[str, float]


@dataclasses.dataclass(frozen=True, slots=True)
class MedicaoReducao:
    """A medição de todas as máscaras e a regra que o critério escolhe.

    Attributes:
        linhas: Uma por máscara com fissura, na ordem do índice.
        cldice_medio: Média por máscara, por regra.
        dice_medio: Média por máscara, por regra.
        escolhida: A regra escolhida pelo critério da A98.
    """

    linhas: tuple[LinhaReducao, ...]
    cldice_medio: dict[str, float]
    dice_medio: dict[str, float]
    escolhida: str


def medir_reducao(
    raiz: Path,
    fonte_id: str,
    progresso: Callable[[int, int], None] | None = None,
) -> MedicaoReducao:
    """Mede a ida e volta das máscaras do treino com as duas regras.

    Args:
        raiz: Raiz do projeto.
        fonte_id: Identificador da fonte.
        progresso: Chamado com (máscaras medidas, total) depois de cada uma.

    Raises:
        FileNotFoundError: Se faltar o índice, a divisão ou alguma máscara.
        ValueError: Se o índice não for o atual, uma máscara não tiver o
            tamanho dele, ou nenhuma tiver fissura.
    """
    treino, _, ler = mascaras_do_treino(raiz, fonte_id)
    fator = REGRAS.fator_escala_reduzida
    linhas = []
    for numero, item in enumerate(treino, start=1):
        original = ler(item)
        if original.any():
            do_original = esqueleto(original, REGRAS.metodo_esqueleto)
            notas: tuple[dict[str, float], dict[str, float]] = ({}, {})
            for regra in (MAIORIA, QUALQUER):
                volta = ida_e_volta(original, fator, regra)
                da_volta = esqueleto(volta, REGRAS.metodo_esqueleto)
                partes = contar_esqueletos(volta, original, da_volta, do_original)
                notas[0][regra] = cldice_de_contagens(partes) or 0.0
                notas[1][regra] = dice(contar(volta, original)) or 0.0
            linhas.append(LinhaReducao(item.foto, *notas))
        if progresso is not None:
            progresso(numero, len(treino))
    if not linhas:
        raise ValueError("Não há fissura nas máscaras do treino.")
    medias = [
        {
            regra: sum(getattr(linha, nome)[regra] for linha in linhas) / len(linhas)
            for regra in (MAIORIA, QUALQUER)
        }
        for nome in ("cldice", "dice")
    ]
    return MedicaoReducao(
        tuple(linhas), *medias, escolher_regra(medias[0], GANHO_MINIMO_CLDICE)
    )


def caminho_continuidade(raiz: Path) -> Path:
    """Devolve ``reports/resolucao/continuidade_mascaras.json``."""
    return raiz / "reports" / "resolucao" / "continuidade_mascaras.json"


def gravar_continuidade(raiz: Path, medicao: MedicaoReducao) -> Path:
    """Grava a medição com o que a define; devolve o caminho."""
    dados = {
        "formato": FORMATO,
        "conjunto": "treino",
        "sha256_split": sha256_do_arquivo(caminho_split(raiz)),
        "fator": REGRAS.fator_escala_reduzida,
        "limiar_binarizacao": REGRAS.limiar_binarizacao,
        "metodo_esqueleto": REGRAS.metodo_esqueleto,
        "ampliacao": "repetição, igual à bilinear com limiar 0,5 no fator 2",
        "ganho_minimo_cldice": GANHO_MINIMO_CLDICE,
        "versoes": {nome: version(nome) for nome in ("numpy", "scikit-image")},
        "escolhida": medicao.escolhida,
        "cldice_medio": medicao.cldice_medio,
        "dice_medio": medicao.dice_medio,
        "linhas": [dataclasses.asdict(linha) for linha in medicao.linhas],
    }
    destino = caminho_continuidade(raiz)
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(dados, ensure_ascii=False, indent=1) + "\n"
    destino.write_text(texto, encoding="utf-8", newline="\n")
    return destino


def formatar_reducao(medicao: MedicaoReducao) -> str:
    """O relatório da medição, com as médias, os quartis e a menor nota."""
    textos = [
        f"Continuidade na máscara reduzida (A98): {len(medicao.linhas)} máscaras "
        "do treino",
        "  regra     clDice médio  1º quartil  mediana  menor    Dice médio",
    ]
    for regra in (MAIORIA, QUALQUER):
        notas = [linha.cldice[regra] for linha in medicao.linhas]
        q1, mediana, _ = quartis(notas)
        textos.append(
            f"  {regra:<9} {medicao.cldice_medio[regra]:.4f}        {q1:.4f}      "
            f"{mediana:.4f}   {min(notas):.4f}   {medicao.dice_medio[regra]:.4f}"
        )
    ganho = medicao.cldice_medio[QUALQUER] - medicao.cldice_medio[MAIORIA]
    pior = min(medicao.linhas, key=lambda linha: linha.cldice[medicao.escolhida])
    textos += [
        f"Ganho da qualquer sobre a maioria: {ganho:+.4f} "
        f"(mínimo para trocar: {GANHO_MINIMO_CLDICE:.4f})",
        f"Regra escolhida: {medicao.escolhida}",
        f"Nota de quem copiasse a máscara reduzida: "
        f"{medicao.cldice_medio[medicao.escolhida]:.4f}",
        f"Menor clDice com ela: {pior.foto}, {pior.cldice[medicao.escolhida]:.4f}",
    ]
    return "\n".join(textos)


def _mostrar_progresso(medidas: int, total: int) -> None:
    if medidas % INTERVALO_PROGRESSO == 0 or medidas == total:
        print(f"  {medidas}/{total} máscaras", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Mede, imprime e grava.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso; 2 em erro.
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.medicao_reducao",
        description="Mede o traçado das fissuras na máscara reduzida (A98).",
    )
    parser.add_argument("--raiz", type=Path, default=Path("."))
    parser.add_argument("fonte_id")
    args = parser.parse_args(argv)
    raiz = args.raiz.resolve()
    try:
        medicao = medir_reducao(raiz, args.fonte_id, _mostrar_progresso)
        destino = gravar_continuidade(raiz, medicao)
    except (ValueError, OSError, KeyError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    print(formatar_reducao(medicao))
    print(f"Gravado em {destino}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
