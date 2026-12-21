"""A análise de erros do S1 (3e; A84, A84a): a tabela por foto da rede.

Uso, a partir da raiz do projeto, no computador local::

    python -m concrete_crack.presentation.analise_erros tabela

O ``tabela`` lê os 3 registros concluídos do S1 e, de cada um, o cache da
escolha final em ``data/treinos/<experiment_id>/cache_escolha``, conferido
pela chave da medida e pelo SHA-256 do vencedor tirado do próprio registro
(os ``.pt`` não precisam estar presentes). Para cada foto da validação, grava
a precisão, o recall, o Dice e o clDice do vencedor no limiar do S1 e, só como
informação, no melhor limiar do clDice, em ``reports/s1_erros/tabela_rede.json``.
Não faz previsão nova. Imprime, por seed, a média do clDice no melhor limiar,
que tem de reproduzir o clDice final do registro (A83).
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config.caminhos import caminho_split
from ..config.regras import REGRAS
from ..domain.agregacao import ImagemAvaliada
from ..domain.analise_erros import LinhaFoto, linha_da_foto
from ..domain.cabecalho_execucao import RegistroExecucao
from ..domain.candidatos import Candidato
from ..domain.escolha_final import medir_candidato
from ..infrastructure.cache_escolha_json import CacheEscolhaJson
from ..infrastructure.registro_divisao_json import carregar_registro_divisao
from .treino import chave_do_cache, cldice_final, ler_s1, pasta_cache_escolha

FORMATO_TABELA = 1


@dataclass(frozen=True, slots=True)
class TabelaSeed:
    """A tabela por foto do vencedor de uma seed do S1.

    Attributes:
        experiment_id: O treino.
        epoca: A época do vencedor.
        limiar_s1: O limiar do S1 (o do Dice do vencedor, A77).
        limiar_cldice: O limiar de maior clDice do vencedor (informativo).
        cldice_final: O clDice final do registro, para conferência.
        no_limiar_s1: Uma linha por foto no limiar do S1.
        no_limiar_cldice: Uma linha por foto no limiar de maior clDice.
    """

    experiment_id: str
    epoca: int
    limiar_s1: float
    limiar_cldice: float
    cldice_final: float
    no_limiar_s1: tuple[LinhaFoto, ...]
    no_limiar_cldice: tuple[LinhaFoto, ...]


def caminho_tabela_rede(raiz: Path) -> Path:
    """Devolve ``reports/s1_erros/tabela_rede.json``."""
    return raiz / "reports" / "s1_erros" / "tabela_rede.json"


def _epoca_do_arquivo(nome: str) -> int:
    if not (nome.startswith("candidato_e") and nome.endswith(".pt")):
        raise ValueError(f"Nome de candidato inesperado no registro: {nome}.")
    return int(nome.removeprefix("candidato_e").removesuffix(".pt"))


def tabela_da_seed(
    raiz: Path, registro: RegistroExecucao, fotos: Sequence[str]
) -> TabelaSeed:
    """A tabela por foto do vencedor de um registro concluído, pelo cache.

    Raises:
        FileNotFoundError: Se faltar a avaliação de alguma foto no cache.
        ValueError: Se o cache tiver outra chave ou outro candidato.
    """
    resultado = registro.resultado
    if resultado is None:
        raise ValueError(
            f"O registro {registro.plano.experiment_id} não tem resultado."
        )
    experiment_id = registro.plano.experiment_id
    shas = {
        _epoca_do_arquivo(nome): sha
        for nome, sha in resultado.hashes_checkpoints.items()
    }
    cache = CacheEscolhaJson(
        pasta_cache_escolha(raiz, experiment_id), chave_do_cache(), shas
    )
    epoca = resultado.melhor_epoca
    avaliadas_por_foto: list[tuple[ImagemAvaliada, ...]] = []
    for foto in fotos:
        avaliadas = cache.ler(epoca, foto)
        if avaliadas is None:
            raise FileNotFoundError(
                f"Falta no cache a foto {foto} do candidato e{epoca:02d} de "
                f"{experiment_id}; rode o escolher desse treino."
            )
        avaliadas_por_foto.append(avaliadas)
    limiares = REGRAS.limiares_frangi
    vencedor = next(
        f.candidato for f in resultado.finalistas if f.candidato.epoca == epoca
    )
    medida = medir_candidato(
        Candidato(epoca, vencedor.dice, vencedor.limiar), avaliadas_por_foto, limiares
    )
    i_s1 = limiares.index(resultado.limiar)
    return TabelaSeed(
        experiment_id=experiment_id,
        epoca=epoca,
        limiar_s1=resultado.limiar,
        limiar_cldice=medida.limiar,
        cldice_final=cldice_final(registro),
        no_limiar_s1=tuple(linha_da_foto(a[i_s1]) for a in avaliadas_por_foto),
        no_limiar_cldice=tuple(
            linha_da_foto(a[medida.indice_limiar]) for a in avaliadas_por_foto
        ),
    )


def tabelas_da_rede(raiz: Path, fotos: Sequence[str] | None = None) -> list[TabelaSeed]:
    """As tabelas das 3 seeds do S1, na ordem das seeds.

    Args:
        raiz: Raiz do projeto.
        fotos: As fotos; None usa as de validação do split, na ordem dele.
    """
    registros, _ = ler_s1(raiz)
    if fotos is None:
        fotos = carregar_registro_divisao(caminho_split(raiz)).divisao.validacao
    return [tabela_da_seed(raiz, registro, fotos) for registro in registros]


def media_cldice(linhas: Sequence[LinhaFoto]) -> float | None:
    """A média do clDice nas fotos com clDice definido, como na A63."""
    valores = [linha.cldice for linha in linhas if linha.cldice is not None]
    return sum(valores) / len(valores) if valores else None


def gravar_tabela_rede(tabelas: Sequence[TabelaSeed], destino: Path) -> None:
    """Grava as tabelas em JSON, com ``null`` onde a métrica não tem definição."""
    dados = {
        "formato": FORMATO_TABELA,
        "limiares": list(REGRAS.limiares_frangi),
        "seeds": [asdict(t) for t in tabelas],
    }
    destino.parent.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
    destino.write_text(texto, encoding="utf-8", newline="\n")


def ler_tabela_rede(caminho: Path) -> list[TabelaSeed]:
    """Lê as tabelas gravadas por ``gravar_tabela_rede``.

    Raises:
        ValueError: Se o formato for outro.
    """
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.get("formato") != FORMATO_TABELA:
        raise ValueError(f"Formato inesperado na tabela: {dados.get('formato')}.")

    def linhas(itens: list[dict]) -> tuple[LinhaFoto, ...]:
        return tuple(LinhaFoto(**item) for item in itens)

    return [
        TabelaSeed(
            experiment_id=s["experiment_id"],
            epoca=s["epoca"],
            limiar_s1=s["limiar_s1"],
            limiar_cldice=s["limiar_cldice"],
            cldice_final=s["cldice_final"],
            no_limiar_s1=linhas(s["no_limiar_s1"]),
            no_limiar_cldice=linhas(s["no_limiar_cldice"]),
        )
        for s in dados["seeds"]
    ]


def _executar_tabela(raiz: Path) -> None:
    tabelas = tabelas_da_rede(raiz)
    destino = caminho_tabela_rede(raiz)
    gravar_tabela_rede(tabelas, destino)
    for t in tabelas:
        no_cldice = media_cldice(t.no_limiar_cldice)
        no_s1 = media_cldice(t.no_limiar_s1)
        print(
            f"{t.experiment_id}: e{t.epoca:02d}; clDice médio no limiar "
            f"{t.limiar_cldice}: {no_cldice:.4f} (registro: {t.cldice_final:.4f}); "
            f"no limiar do S1 ({t.limiar_s1}): {no_s1:.4f}"
        )
    print(
        f"Tabela gravada em {destino}; {len(tabelas[0].no_limiar_s1)} fotos por seed."
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da linha de comando."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=Path.cwd())
    subcomandos = parser.add_subparsers(dest="subcomando", required=True)
    subcomandos.add_parser("tabela", help="a tabela por foto da rede, do cache")
    args = parser.parse_args(argv)
    try:
        if args.subcomando == "tabela":
            _executar_tabela(args.raiz.resolve())
            return 0
    except (FileNotFoundError, ValueError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
