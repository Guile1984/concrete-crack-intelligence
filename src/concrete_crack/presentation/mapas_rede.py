"""Grava os mapas de score dos vencedores do S1 na validação (A101, item 3).

Uso, a partir da raiz do projeto, no computador local e com o ``src/`` commitado::

    python -m concrete_crack.presentation.mapas_rede

Para cada seed do S1, prevê de novo as fotos de validação com o vencedor da
escolha final, na CPU, em float32 e com 50% de sobreposição, e exige que as
contagens de pixels e de esqueleto nos 10 limiares do S1 sejam idênticas às do
cache da escolha. Só então grava o mapa em ``data/interim/mapas_rede/``, fora
do Git, com um recibo. Pode ser interrompido com Ctrl+C: ao rodar de novo, as
fotos já gravadas são conferidas pelo recibo e puladas.

Com os mapas das 3 seeds completos, grava ``manifests/mapas_rede_s1.json``, que
vai para o Git: o SHA-256 de cada mapa, para que toda leitura futura prove que
usou estes. Não lê o treino nem o teste, e não escolhe nada.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config.caminhos import caminho_manifesto_mapas_s1, pasta_mapas_rede
from ..domain.cabecalho_execucao import AmbienteEscolha
from ..infrastructure.gravacao_conferida import gravar_conferido
from ..infrastructure.mapas_rede import ArmazemMapasRede, MapaGravado
from ..ports.escolha_final import FabricaSegmentadores
from ..services.escolha_final import FotoEscolha
from .analise_erros import (
    Vencedor,
    cache_da_escolha_s1,
    fabrica_na_cpu,
    prever_conferido,
    vencedor_do_registro,
)
from .treino import ambiente_da_escolha, fotos_da_escolha, ler_s1

FORMATO = 1
Mostrar = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class MapasDoVencedor:
    """Os mapas de um vencedor, na ordem das fotos da validação."""

    vencedor: Vencedor
    mapas: tuple[MapaGravado, ...]


def gravar_mapas(
    raiz: Path,
    vencedor: Vencedor,
    fotos: Sequence[FotoEscolha],
    ambiente: AmbienteEscolha,
    fabrica: FabricaSegmentadores | None = None,
    mostrar: Mostrar | None = None,
) -> MapasDoVencedor:
    """Grava os mapas que faltam de um vencedor, cada um conferido.

    Args:
        raiz: Raiz do projeto.
        vencedor: O vencedor de um treino do S1.
        fotos: As fotos (nome e leitura).
        ambiente: O código e as versões desta previsão.
        fabrica: A fábrica dos segmentadores; None usa a U-Net na CPU.
        mostrar: Chamado com uma linha por foto.

    Raises:
        FileNotFoundError: Se faltar a avaliação de uma foto no cache.
        ValueError: Se a previsão não reproduzir o cache, se o checkpoint não
            for o do registro, ou se um mapa já gravado for de outra previsão.
    """
    epoca = vencedor.candidato.epoca
    cache = cache_da_escolha_s1(raiz, vencedor)
    armazem = ArmazemMapasRede(
        pasta_mapas_rede(raiz),
        vencedor.experiment_id,
        epoca,
        vencedor.shas[epoca],
        ambiente,
    )
    segmentador = None
    mapas = []
    for feitas, (foto, carregar) in enumerate(fotos, start=1):
        inicio = time.perf_counter()
        gravado = armazem.ler_recibo(foto)
        situacao = "já gravada"
        if gravado is None:
            guardadas = cache.ler(epoca, foto)
            if guardadas is None:
                raise FileNotFoundError(f"Falta no cache a foto {foto}.")
            if segmentador is None:
                if fabrica is None:
                    fabrica = fabrica_na_cpu(raiz, vencedor.experiment_id)
                if fabrica.sha256(epoca) != vencedor.shas[epoca]:
                    raise ValueError(
                        f"O checkpoint e{epoca:02d} de {vencedor.experiment_id} não "
                        "é o do registro."
                    )
                segmentador = fabrica.segmentador(vencedor.candidato)
            _, _, mapa = prever_conferido(foto, carregar, segmentador, guardadas)
            gravado = armazem.gravar(foto, mapa)
            situacao = "conferida e gravada"
        mapas.append(gravado)
        if mostrar is not None:
            segundos = time.perf_counter() - inicio
            mostrar(
                f"  {vencedor.experiment_id} {feitas:2d}/{len(fotos)} {foto}: "
                f"{situacao} ({segundos:.1f} s)"
            )
    return MapasDoVencedor(vencedor, tuple(mapas))


def gravar_manifesto(
    raiz: Path, conjuntos: Sequence[MapasDoVencedor], ambiente: AmbienteEscolha
) -> Path:
    """Grava o manifesto dos mapas; devolve o caminho."""
    dados = {
        "formato": FORMATO,
        "conjunto": "validacao",
        "arvore_src": ambiente.arvore_src,
        "precisao": ambiente.precisao,
        "sobreposicao": ambiente.sobreposicao,
        "versoes": dict(ambiente.versoes),
        "vencedores": [
            {
                "experiment_id": c.vencedor.experiment_id,
                "epoca": c.vencedor.candidato.epoca,
                "sha256_candidato": c.vencedor.shas[c.vencedor.candidato.epoca],
                "mapas": [asdict(mapa) for mapa in c.mapas],
            }
            for c in conjuntos
        ],
    }
    destino = caminho_manifesto_mapas_s1(raiz)
    texto = json.dumps(dados, ensure_ascii=False, indent=1) + "\n"
    gravar_conferido(texto.encode("utf-8"), destino)
    return destino


def ler_manifesto(raiz: Path) -> dict[tuple[str, int], tuple[MapaGravado, ...]]:
    """Os mapas do manifesto versionado, por (treino, época do vencedor).

    Raises:
        FileNotFoundError: Se o manifesto não existir; rode o ``mapas_rede``.
    """
    dados = json.loads(caminho_manifesto_mapas_s1(raiz).read_text(encoding="utf-8"))
    return {
        (v["experiment_id"], v["epoca"]): tuple(MapaGravado(**m) for m in v["mapas"])
        for v in dados["vencedores"]
    }


def gravar_mapas_do_s1(
    raiz: Path,
    ambiente: AmbienteEscolha | None = None,
    fabrica: FabricaSegmentadores | None = None,
    fotos: Sequence[FotoEscolha] | None = None,
    mostrar: Mostrar | None = None,
) -> tuple[Path, tuple[MapasDoVencedor, ...]]:
    """Grava os mapas dos 3 vencedores do S1 e, no fim, o manifesto.

    Args:
        raiz: Raiz do projeto.
        ambiente: O ambiente da previsão; None lê o desta máquina.
        fabrica: A fábrica dos segmentadores; None usa a U-Net na CPU.
        fotos: As fotos; None usa as de validação do split.
        mostrar: Chamado com uma linha por foto.

    Raises:
        RuntimeError: Se houver mudanças não commitadas em ``src/``.
        FileNotFoundError, ValueError: Como em ``gravar_mapas``.
    """
    registros, _ = ler_s1(raiz)
    if ambiente is None:
        ambiente = ambiente_da_escolha(raiz)
    if fotos is None:
        fotos = fotos_da_escolha(raiz)
    conjuntos = tuple(
        gravar_mapas(
            raiz, vencedor_do_registro(registro), fotos, ambiente, fabrica, mostrar
        )
        for registro in registros
    )
    return gravar_manifesto(raiz, conjuntos, ambiente), conjuntos


def main(argv: Sequence[str] | None = None) -> int:
    """Grava os mapas e o manifesto.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso; 2 em erro; 130 se interrompido com Ctrl+C.
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.mapas_rede",
        description="Grava os mapas de score dos vencedores do S1 (A101).",
    )
    parser.add_argument("--raiz", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    try:
        destino, conjuntos = gravar_mapas_do_s1(
            args.raiz.resolve(), mostrar=lambda linha: print(linha, flush=True)
        )
    except (ValueError, OSError, KeyError, RuntimeError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrompido; rode de novo para continuar.", file=sys.stderr)
        return 130
    mapas = [mapa for conjunto in conjuntos for mapa in conjunto.mapas]
    gigabytes = sum(mapa.tamanho for mapa in mapas) / 1e9
    print(
        f"{len(mapas)} mapas de {len(conjuntos)} vencedores, {gigabytes:.1f} GB; as "
        "contagens refazem o cache da escolha final em todas as fotos."
    )
    print(f"Manifesto gravado em {destino}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
