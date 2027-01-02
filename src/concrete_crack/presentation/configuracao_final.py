"""Escolhe o limiar e a limpeza únicos e congela a configuração (A101 e A111).

Uso, a partir da raiz do projeto::

    python -m concrete_crack.presentation.configuracao_final

Lê os mapas gravados dos 3 vencedores do S1 nas 69 fotos de validação e mede as
36 combinações de limiar e limpeza, na resolução nativa. Sem limpeza e nos 10
limiares antigos, tem de refazer o clDice do registro de cada seed; senão, para.
Vence um único par para as 3 seeds, o de maior média do clDice; o Dice e as
métricas da A103 aparecem ao lado, sem decidir.

O progresso fica em ``data/treinos/<treino>/cache_final/``, fora do Git: depois
de um Ctrl+C, as fotos prontas não são medidas de novo. No fim, grava
``reports/configuracao_final/selecao.json`` e ``manifests/configuracao_final.json``,
o único lugar de onde o teste da 4e vai ler a configuração; congelado, ele não é
trocado por outro. Não lê o treino nem o teste.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config.caminhos import caminho_configuracao_final, pasta_mapas_rede
from ..config.regras import REGRAS
from ..domain.agregacao import ImagemAvaliada, resumir
from ..domain.cabecalho_execucao import AmbienteEscolha, RegistroExecucao
from ..domain.configuracao_final import (
    Combinacao,
    ConfiguracaoFinal,
    EscolhaDoPar,
    RedeCongelada,
    avaliar_combinacoes,
    escolher_par,
    montar_combinacoes,
)
from ..domain.identidade_execucao import hash_das_regras
from ..domain.posprocessamento import binarizar, remover_componentes_pequenos
from ..domain.tolerancia import ContagensTolerancia, contar_tolerancia
from ..domain.triagem_tiles import ContagensTiles, contar_tiles
from ..infrastructure.arquivos import sha256_do_arquivo
from ..infrastructure.cache_escolha_json import CacheEscolhaJson
from ..infrastructure.configuracao_final_json import gravar_configuracao_final
from ..infrastructure.mapas_rede import caminho_do_mapa, ler_mapa
from ..services.escolha_final import FotoEscolha
from .analise_erros import vencedor_do_registro
from .comparar_resolucao import (
    complementares,
    conferir_com_o_registro,
    mapas_gravados,
)
from .mapas_rede import manifesto_do_treino
from .treino import (
    ambiente_da_escolha,
    chave_do_cache,
    fotos_da_escolha,
    ler_s1,
    pasta_local_do_treino,
)

FORMATO = 1
Mostrar = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class MedidaDaSeed:
    """Uma rede do S1 medida em toda a grade.

    Attributes:
        rede: A rede, com o SHA-256 dos pesos.
        por_foto: Para cada foto, as contagens de cada combinação.
    """

    rede: RedeCongelada
    por_foto: tuple[tuple[ImagemAvaliada, ...], ...]


def combinacoes_da_rede() -> tuple[Combinacao, ...]:
    """As 36 combinações da A101."""
    return montar_combinacoes(REGRAS.limiares_rede, REGRAS.tamanhos_minimos_rede)


def caminho_selecao(raiz: Path) -> Path:
    """Devolve ``reports/configuracao_final/selecao.json``."""
    return raiz / "reports" / "configuracao_final" / "selecao.json"


def _cache(
    raiz: Path, registro: RegistroExecucao, ambiente: AmbienteEscolha
) -> CacheEscolhaJson:
    treino = registro.plano.experiment_id
    chave = {
        **chave_do_cache(raiz, registro.plano, ambiente),
        "limiares": [[c.limiar, c.tamanho_minimo] for c in combinacoes_da_rede()],
        "hash_regras": hash_das_regras(asdict(REGRAS)),
        "sha256_manifesto_mapas": sha256_do_arquivo(manifesto_do_treino(raiz, treino)),
    }
    return CacheEscolhaJson(
        pasta_local_do_treino(raiz, treino) / "cache_final",
        chave,
        vencedor_do_registro(registro).shas,
    )


def medir_seed(
    raiz: Path,
    registro: RegistroExecucao,
    fotos: Sequence[FotoEscolha],
    ambiente: AmbienteEscolha,
    mostrar: Mostrar | None = None,
) -> MedidaDaSeed:
    """Mede uma rede nas 36 combinações, aproveitando as fotos já prontas.

    Raises:
        FileNotFoundError: Se faltar o manifesto ou um mapa.
        ValueError: Se um mapa não for o do manifesto, o progresso guardado for
            de outra medida, ou a medida não refizer o clDice do registro.
    """
    vencedor = vencedor_do_registro(registro)
    treino, epoca = vencedor.experiment_id, vencedor.candidato.epoca
    gravados = mapas_gravados(raiz, vencedor, [foto for foto, _ in fotos])
    cache = _cache(raiz, registro, ambiente)
    combinacoes = combinacoes_da_rede()
    por_foto = []
    for feitas, (foto, carregar) in enumerate(fotos, start=1):
        inicio = time.perf_counter()
        avaliadas = cache.ler(epoca, foto)
        origem = "pronta"
        if avaliadas is None:
            caminho = caminho_do_mapa(pasta_mapas_rede(raiz), treino, epoca, foto)
            avaliadas = avaliar_combinacoes(
                foto,
                ler_mapa(caminho, gravados[foto]),
                carregar()[1],
                combinacoes,
                REGRAS.metodo_esqueleto,
                REGRAS.conectividade_componentes,
            )
            cache.gravar(epoca, foto, avaliadas)
            origem = f"{time.perf_counter() - inicio:.1f} s"
        por_foto.append(avaliadas)
        if mostrar is not None:
            mostrar(f"  {treino}: {feitas}/{len(fotos)} fotos ({origem})")
    sem_limpeza = [i for i, c in enumerate(combinacoes) if c.tamanho_minimo == 0]
    conferir_com_o_registro(registro, [[a[i] for i in sem_limpeza] for a in por_foto])
    return MedidaDaSeed(
        RedeCongelada(treino, registro.plano.seed, epoca, vencedor.shas[epoca]),
        tuple(por_foto),
    )


def _medias(medida: MedidaDaSeed) -> list[dict[str, float]]:
    """O clDice e o Dice médios por foto de cada combinação."""
    linhas = []
    for avaliadas in zip(*medida.por_foto, strict=True):
        resumo = resumir(avaliadas)
        if resumo.cldice.valor is None or resumo.dice.valor is None:
            raise ValueError("Nenhuma foto tem fissura: não há nota.")
        linhas.append({"cldice": resumo.cldice.valor, "dice": resumo.dice.valor})
    return linhas


def contagens_no_vencedor(
    raiz: Path, medida: MedidaDaSeed, par: Combinacao, fotos: Sequence[FotoEscolha]
) -> tuple[list[ContagensTolerancia], list[ContagensTiles]]:
    """As contagens da A103, só na combinação vencedora."""
    rede = medida.rede
    registro = next(
        r for r in ler_s1(raiz)[0] if r.plano.experiment_id == rede.experiment_id
    )
    gravados = mapas_gravados(
        raiz, vencedor_do_registro(registro), [foto for foto, _ in fotos]
    )
    tolerancias, tiles = [], []
    for foto, carregar in fotos:
        caminho = caminho_do_mapa(
            pasta_mapas_rede(raiz), rede.experiment_id, rede.epoca, foto
        )
        gabarito = carregar()[1]
        previsao = remover_componentes_pequenos(
            binarizar(ler_mapa(caminho, gravados[foto]), par.limiar),
            par.tamanho_minimo,
            REGRAS.conectividade_componentes,
        )
        tolerancias.append(contar_tolerancia(previsao, gabarito, REGRAS.tolerancia_f1))
        tiles.append(
            contar_tiles(
                previsao, gabarito, REGRAS.lado_tile_nativo, REGRAS.minimo_pixels_tile
            )
        )
    return tolerancias, tiles


def _contagens(
    avaliada: ImagemAvaliada, tolerancia: ContagensTolerancia, tiles: ContagensTiles
) -> dict[str, list[int]]:
    """As contagens de uma foto, na ordem dos campos de cada classe."""
    partes = {
        "pixels": avaliada.pixels,
        "esqueletos": avaliada.esqueletos,
        "tolerancia": tolerancia,
        "tiles": tiles,
    }
    return {nome: list(asdict(parte).values()) for nome, parte in partes.items()}


def montar_relatorio(
    medidas: Sequence[MedidaDaSeed],
    escolha: EscolhaDoPar,
    extras: Sequence[tuple[Sequence[ContagensTolerancia], Sequence[ContagensTiles]]],
) -> dict:
    """O relatório da escolha, com as contagens por foto do par vencedor."""
    combinacoes = combinacoes_da_rede()
    por_seed = [_medias(medida) for medida in medidas]
    return {
        "formato": FORMATO,
        "conjunto": "validacao",
        "hash_regras": hash_das_regras(asdict(REGRAS)),
        "combinacoes": [[c.limiar, c.tamanho_minimo] for c in combinacoes],
        "vencedora": {
            "indice": escolha.indice,
            "limiar": escolha.combinacao.limiar,
            "tamanho_minimo": escolha.combinacao.tamanho_minimo,
            "cldice_medio": escolha.cldice_medio,
            "limiar_na_ponta": escolha.combinacao.limiar == REGRAS.limiares_rede[-1],
        },
        "seeds": {
            medida.rede.experiment_id: {
                "epoca": medida.rede.epoca,
                "cldice": [linha["cldice"] for linha in linhas],
                "dice": [linha["dice"] for linha in linhas],
                "complementares": complementares(tolerancias, tiles),
                "fotos": {
                    avaliadas[escolha.indice].imagem: _contagens(
                        avaliadas[escolha.indice], tolerancia, tile
                    )
                    for avaliadas, tolerancia, tile in zip(
                        medida.por_foto, tolerancias, tiles, strict=True
                    )
                },
            }
            for medida, linhas, (tolerancias, tiles) in zip(
                medidas, por_seed, extras, strict=True
            )
        },
    }


def formatar(dados: dict) -> str:
    """O par vencedor, a tabela das combinações e as métricas da A103."""
    seeds = list(dados["seeds"].values())

    def medias(nome: str) -> list[float]:
        return [
            sum(notas) / len(seeds)
            for notas in zip(*(seed[nome] for seed in seeds), strict=True)
        ]

    cldice, dice = medias("cldice"), medias("dice")
    tamanhos = REGRAS.tamanhos_minimos_rede
    titulo = "".join(f"{f'limpeza {t}':>16}" for t in tamanhos)
    textos = [
        "Configuração final (A101, item 5), validação, média das 3 seeds",
        "clDice por limiar e limpeza, com o Dice entre parênteses:",
        f"  limiar{titulo}",
    ]
    for i in range(0, len(cldice), len(tamanhos)):
        notas = "".join(
            f"{f'{cldice[j]:.4f} ({dice[j]:.4f})':>16}"
            for j in range(i, i + len(tamanhos))
        )
        textos.append(f"  {dados['combinacoes'][i][0]:<6}{notas}")
    v = dados["vencedora"]
    aviso = " (ponta da grade: relate)" if v["limiar_na_ponta"] else ""
    sem = max(cldice[:: len(tamanhos)])
    textos += [
        f"Vencedora: limiar {v['limiar']}{aviso}, limpeza de {v['tamanho_minimo']} px",
        f"  clDice médio {v['cldice_medio']:.4f}; Dice médio {dice[v['indice']]:.4f}",
        f"  a limpeza ganha {v['cldice_medio'] - sem:+.4f} sobre o melhor sem ela",
        "Por seed, no par vencedor, sem efeito na escolha (A103):",
    ]
    for nome, seed in dados["seeds"].items():
        c, i = seed["complementares"], v["indice"]
        textos.append(
            f"  {nome} (e{seed['epoca']:02d}): clDice {seed['cldice'][i]:.4f}; Dice "
            f"{seed['dice'][i]:.4f}; F1 com tolerância {c['f1_tolerante']:.4f}; por "
            f"tile, recall {c['recall_por_tile']:.4f} e alarme falso "
            f"{c['alarme_falso_por_tile']:.4f}"
        )
    return "\n".join(textos)


def congelar(
    raiz: Path,
    ambiente: AmbienteEscolha | None = None,
    fotos: Sequence[FotoEscolha] | None = None,
    mostrar: Mostrar | None = None,
) -> tuple[dict, ConfiguracaoFinal]:
    """Mede, escolhe o par, grava o relatório e congela a configuração.

    Args:
        raiz: Raiz do projeto.
        ambiente: O ambiente da medida; None lê o desta máquina.
        fotos: As fotos de validação; None lê as do split.
        mostrar: Chamado com uma linha por foto.

    Raises:
        RuntimeError: Se houver mudanças não commitadas em ``src/``.
        ValueError: Como em ``medir_seed``, ou se outra configuração já estiver
            congelada; nesse caso o relatório também não muda.
    """
    if ambiente is None:
        ambiente = ambiente_da_escolha(raiz)
    if fotos is None:
        fotos = fotos_da_escolha(raiz)
    medidas = [
        medir_seed(raiz, registro, fotos, ambiente, mostrar)
        for registro in ler_s1(raiz)[0]
    ]
    escolha = escolher_par(
        [[linha["cldice"] for linha in _medias(m)] for m in medidas],
        combinacoes_da_rede(),
    )
    extras = [
        contagens_no_vencedor(raiz, m, escolha.combinacao, fotos) for m in medidas
    ]
    dados = montar_relatorio(medidas, escolha, extras)
    conteudo = json.dumps(dados, ensure_ascii=False, indent=1) + "\n"
    destino = caminho_selecao(raiz)
    if caminho_configuracao_final(raiz).exists() and (
        not destino.exists() or destino.read_text(encoding="utf-8") != conteudo
    ):
        raise ValueError(
            "A configuração já está congelada, e esta medida não a refaz (A111). "
            "Nada mudou."
        )
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(conteudo, encoding="utf-8", newline="\n")
    configuracao = ConfiguracaoFinal(
        escala=1,
        limiar=escolha.combinacao.limiar,
        tamanho_minimo=escolha.combinacao.tamanho_minimo,
        conectividade=REGRAS.conectividade_componentes,
        sobreposicao=ambiente.sobreposicao,
        precisao=ambiente.precisao,
        hash_regras=dados["hash_regras"],
        sha256_selecao=sha256_do_arquivo(destino),
        redes=tuple(medida.rede for medida in medidas),
    )
    gravar_configuracao_final(configuracao, caminho_configuracao_final(raiz))
    return dados, configuracao


def main(argv: Sequence[str] | None = None) -> int:
    """Mede, escolhe, imprime e congela.

    Args:
        argv: Argumentos da linha de comando; None usa ``sys.argv``.

    Returns:
        0 em sucesso; 2 em erro; 130 se interrompido.
    """
    parser = argparse.ArgumentParser(
        prog="python -m concrete_crack.presentation.configuracao_final",
        description="Escolhe o limiar e a limpeza e congela a configuração (A111).",
    )
    parser.add_argument("--raiz", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    raiz = args.raiz.resolve()
    try:
        dados, _ = congelar(
            raiz, mostrar=lambda linha: print(linha, file=sys.stderr, flush=True)
        )
    except KeyboardInterrupt:
        print("Interrompido; as fotos prontas ficaram guardadas.", file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, RuntimeError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    print(formatar(dados))
    print(f"Gravado em {caminho_selecao(raiz)}")
    print(f"Configuração congelada em {caminho_configuracao_final(raiz)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
