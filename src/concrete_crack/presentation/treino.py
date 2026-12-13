"""Comando do treino da U-Net (Sprint 3b, peça 9, A79).

Uso, a partir da raiz do projeto, tudo numa linha só::

    python -m concrete_crack.presentation.treino planejar <experiment_id>
        --seed 20261205 --hipotese "..." --variavel "..." --referencia "..."

O ``planejar`` roda no computador local e grava o registro "planejado" em
``experiments/<experiment_id>.json``: o plano com a cópia de todos os campos
de ``REGRAS`` e o hash deles, a versão do CCSD da ficha de procedência, o
hash do manifesto de arquivos e o do split, e a seed, que tem de ser uma das
``seeds_treino`` (A76). O arquivo é commitado antes de rodar (A79, item 1), e
o comando recusa sobrescrever um registro que já existe.
"""

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ..config.caminhos import caminho_fontes, caminho_manifesto_arquivos, caminho_split
from ..config.regras import REGRAS
from ..domain.cabecalho_execucao import Plano, RegistroExecucao
from ..domain.identidade_execucao import hash_das_regras
from ..domain.registro_execucao import Andamento
from ..infrastructure.arquivos import sha256_do_arquivo
from ..infrastructure.manifesto import carregar_fontes
from ..infrastructure.registro_divisao_json import carregar_registro_divisao
from ..infrastructure.registro_execucao_json import gravar_registro

FONTE_TREINO = "ccsd"


def caminho_registro_execucao(raiz: Path, experiment_id: str) -> Path:
    """Devolve o caminho do registro de uma execução no repositório.

    Args:
        raiz: Raiz do projeto.
        experiment_id: Identificador da execução.

    Returns:
        O caminho de ``experiments/<experiment_id>.json``.
    """
    return raiz / "experiments" / f"{experiment_id}.json"


def regras_do_plano() -> dict:
    """Todos os campos de ``REGRAS`` como ficam no JSON (tuplas viram listas).

    O hash é o mesmo com tuplas ou listas, porque o texto canônico as escreve
    iguais; a ida e volta pelo JSON só faz a cópia em memória ser igual à que
    a leitura do registro devolve.
    """
    return json.loads(json.dumps(dataclasses.asdict(REGRAS)))


def planejar(
    raiz: Path,
    experiment_id: str,
    seed: int,
    hipotese: str,
    variavel_alterada: str,
    execucao_referencia: str,
) -> RegistroExecucao:
    """Monta o plano a partir das regras e dos manifestos e grava o registro.

    Args:
        raiz: Raiz do projeto.
        experiment_id: Identificador, igual ao nome do arquivo.
        seed: Uma das ``REGRAS.seeds_treino``.
        hipotese: O que a execução quer mostrar.
        variavel_alterada: O que muda em relação à referência.
        execucao_referencia: O ``experiment_id`` comparado.

    Returns:
        O registro gravado, com status "planejado".

    Raises:
        FileExistsError: Se o registro já existir.
        FileNotFoundError: Se faltar a ficha, o manifesto ou o split.
        ValueError: Se a seed não for uma das pré-registradas, o split não
            for do manifesto atual, ou o plano for inválido (identificador,
            textos vazios).
    """
    destino = caminho_registro_execucao(raiz, experiment_id)
    if destino.exists():
        raise FileExistsError(
            f"O registro {destino.name} já existe; um plano não se reescreve. "
            "Outra hipótese é outro experiment_id."
        )
    if seed not in REGRAS.seeds_treino:
        raise ValueError(
            f"A seed {seed} não é uma das seeds_treino {REGRAS.seeds_treino} (A76)."
        )
    fichas = {ficha.id: ficha for ficha in carregar_fontes(caminho_fontes(raiz))}
    manifesto = caminho_manifesto_arquivos(raiz, FONTE_TREINO)
    sha_manifesto = sha256_do_arquivo(manifesto)
    split = caminho_split(raiz)
    if carregar_registro_divisao(split).sha256_manifesto != sha_manifesto:
        raise ValueError("O split não é do manifesto de arquivos atual.")
    regras = regras_do_plano()
    plano = Plano(
        experiment_id=experiment_id,
        hipotese=hipotese,
        variavel_alterada=variavel_alterada,
        execucao_referencia=execucao_referencia,
        fonte_id=FONTE_TREINO,
        versao_dataset=fichas[FONTE_TREINO].versao,
        sha256_manifesto=sha_manifesto,
        sha256_split=sha256_do_arquivo(split),
        seed=seed,
        regras=regras,
        hash_regras=hash_das_regras(regras),
    )
    registro = RegistroExecucao(plano=plano, andamento=Andamento())
    destino.parent.mkdir(parents=True, exist_ok=True)
    gravar_registro(registro, destino)
    return registro


def main(argv: Sequence[str] | None = None) -> int:
    """Executa um subcomando do treino.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso; 2 em erro.
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.treino",
        description="Planeja e roda os treinos da U-Net (A79).",
    )
    parser.add_argument(
        "--raiz", type=Path, default=Path("."), help="raiz do projeto (padrão: .)"
    )
    subcomandos = parser.add_subparsers(dest="subcomando", required=True)
    planejar_p = subcomandos.add_parser(
        "planejar", help="grava o registro planejado em experiments/"
    )
    planejar_p.add_argument("experiment_id")
    planejar_p.add_argument("--seed", type=int, required=True)
    planejar_p.add_argument("--hipotese", required=True)
    planejar_p.add_argument("--variavel", required=True)
    planejar_p.add_argument("--referencia", required=True)
    args = parser.parse_args(argv)
    raiz = args.raiz.resolve()
    try:
        registro = planejar(
            raiz,
            args.experiment_id,
            args.seed,
            args.hipotese,
            args.variavel,
            args.referencia,
        )
    except (ValueError, OSError, KeyError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    plano = registro.plano
    destino = caminho_registro_execucao(raiz, plano.experiment_id)
    print(f"Registro planejado gravado em {destino}")
    print(f"Seed: {plano.seed}; hash das regras: {plano.hash_regras[:12]}")
    print("Faça o commit e o push antes de rodar no Colab (A79, item 1).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
