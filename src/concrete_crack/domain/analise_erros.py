"""A tabela por foto e a seleção das fotos da análise de erros (A84, A84a).

Funções puras, sem disco. A tabela leva, de cada foto, a precisão, o recall,
o Dice e o clDice tirados das contagens já guardadas; uma métrica sem
definição (por exemplo, a precisão de uma foto em que nada foi previsto) fica
``None`` na tabela e conta como 0 na seleção (A84a). A seleção forma os seis
grupos da A84 (item 3), com empate decidido pelo nome da foto, e devolve a
união sem repetição, cada foto com os seus grupos de origem. O Frangi da
comparação é a melhor configuração sem limpeza da grade da A66, a mesma que
deu a referência da A79 (regra 3).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .agregacao import ImagemAvaliada
from .grade import ConfiguracaoFrangi
from .metricas import cldice_de_contagens, dice, precisao, recall

PIORES_CLDICE = "piores clDice"
MELHORES_CLDICE = "melhores clDice"
MENOR_RECALL = "menores recall"
MENOR_PRECISAO = "menores precisões"
MAIOR_AMPLITUDE = "maiores amplitudes entre seeds"
MAIOR_PERDA_FRANGI = "maiores perdas para o Frangi"
GRUPOS = (
    PIORES_CLDICE,
    MELHORES_CLDICE,
    MENOR_RECALL,
    MENOR_PRECISAO,
    MAIOR_AMPLITUDE,
    MAIOR_PERDA_FRANGI,
)


@dataclass(frozen=True, slots=True)
class LinhaFoto:
    """As quatro métricas de uma foto; ``None`` onde não há definição."""

    foto: str
    precisao: float | None
    recall: float | None
    dice: float | None
    cldice: float | None


def linha_da_foto(avaliada: ImagemAvaliada) -> LinhaFoto:
    """As métricas de uma foto a partir das contagens de um limiar."""
    return LinhaFoto(
        avaliada.imagem,
        precisao(avaliada.pixels),
        recall(avaliada.pixels),
        dice(avaliada.pixels),
        cldice_de_contagens(avaliada.esqueletos),
    )


def para_selecao(valor: float | None) -> float:
    """Uma métrica sem definição conta como 0, a pior possível (A84a)."""
    return 0.0 if valor is None else valor


def seed_mediana(cldice_por_seed: Mapping[str, float]) -> str:
    """A seed do clDice final mediano (A84, item 3).

    Raises:
        ValueError: Com um número par de seeds, que não tem mediana única.
    """
    if len(cldice_por_seed) % 2 == 0:
        raise ValueError("A mediana pede um número ímpar de seeds.")
    ordem = sorted(cldice_por_seed, key=lambda s: (cldice_por_seed[s], s))
    return ordem[len(ordem) // 2]


def amplitudes_por_foto(tabelas: Sequence[Sequence[LinhaFoto]]) -> dict[str, float]:
    """A amplitude do clDice de cada foto entre as seeds.

    Raises:
        ValueError: Com menos de duas tabelas ou fotos diferentes entre elas.
    """
    if len(tabelas) < 2:
        raise ValueError("A amplitude pede pelo menos duas seeds.")
    fotos = [linha.foto for linha in tabelas[0]]
    if any([linha.foto for linha in t] != fotos for t in tabelas):
        raise ValueError("As tabelas das seeds devem ter as mesmas fotos, na ordem.")
    amplitudes = {}
    for i, foto in enumerate(fotos):
        valores = [para_selecao(t[i].cldice) for t in tabelas]
        amplitudes[foto] = max(valores) - min(valores)
    return amplitudes


@dataclass(frozen=True, slots=True)
class FotoSelecionada:
    """Uma foto da seleção e os grupos que a trouxeram, na ordem da A84."""

    foto: str
    grupos: tuple[str, ...]


def _menores(valores: Mapping[str, float], n: int) -> list[str]:
    return sorted(valores, key=lambda f: (valores[f], f))[:n]


def _maiores(valores: Mapping[str, float], n: int) -> list[str]:
    return sorted(valores, key=lambda f: (-valores[f], f))[:n]


def selecionar(
    linhas: Sequence[LinhaFoto],
    amplitudes: Mapping[str, float],
    perdas_frangi: Mapping[str, float],
    tamanho_grupo: int,
) -> tuple[FotoSelecionada, ...]:
    """Os seis grupos da A84 e a união sem repetição.

    Args:
        linhas: A tabela da seed mediana, no limiar do S1.
        amplitudes: A amplitude do clDice de cada foto entre as seeds.
        perdas_frangi: O clDice do Frangi menos o da rede, por foto.
        tamanho_grupo: Fotos por grupo.

    Returns:
        As fotos na ordem em que aparecem pela primeira vez, grupo a grupo.

    Raises:
        ValueError: Se as três fontes não tiverem as mesmas fotos, ou se uma
            foto se repetir na tabela.
    """
    fotos = [linha.foto for linha in linhas]
    if len(set(fotos)) != len(fotos):
        raise ValueError("Cada foto deve aparecer uma única vez na tabela.")
    if set(amplitudes) != set(fotos) or set(perdas_frangi) != set(fotos):
        raise ValueError(
            "A tabela, as amplitudes e as perdas devem ter as mesmas fotos."
        )
    cldice = {linha.foto: para_selecao(linha.cldice) for linha in linhas}
    rec = {linha.foto: para_selecao(linha.recall) for linha in linhas}
    prec = {linha.foto: para_selecao(linha.precisao) for linha in linhas}
    grupos = {
        PIORES_CLDICE: _menores(cldice, tamanho_grupo),
        MELHORES_CLDICE: _maiores(cldice, tamanho_grupo),
        MENOR_RECALL: _menores(rec, tamanho_grupo),
        MENOR_PRECISAO: _menores(prec, tamanho_grupo),
        MAIOR_AMPLITUDE: _maiores(amplitudes, tamanho_grupo),
        MAIOR_PERDA_FRANGI: _maiores(perdas_frangi, tamanho_grupo),
    }
    origem: dict[str, list[str]] = {}
    for grupo in GRUPOS:
        for foto in grupos[grupo]:
            origem.setdefault(foto, []).append(grupo)
    return tuple(FotoSelecionada(foto, tuple(g)) for foto, g in origem.items())


def configuracao_sem_limpeza(
    grade: Sequence[tuple[ConfiguracaoFrangi, float]],
) -> tuple[int, ConfiguracaoFrangi, float]:
    """A melhor configuração sem limpeza da grade, com empate na ordem dela.

    Args:
        grade: Cada configuração com o seu clDice médio, na ordem da grade.

    Returns:
        A posição na grade, a configuração e o clDice.

    Raises:
        ValueError: Se nenhuma configuração for sem limpeza.
    """
    sem = [(i, c, v) for i, (c, v) in enumerate(grade) if c.tamanho_minimo == 0]
    if not sem:
        raise ValueError("A grade não tem configuração sem limpeza.")
    return max(sem, key=lambda item: (item[2], -item[0]))


def perdas_para_o_frangi(
    rede: Sequence[LinhaFoto], frangi: Sequence[LinhaFoto]
) -> dict[str, float]:
    """O clDice do Frangi menos o da rede, por foto (indefinido conta 0).

    Raises:
        ValueError: Se as duas tabelas não tiverem as mesmas fotos.
    """
    do_frangi = {linha.foto: para_selecao(linha.cldice) for linha in frangi}
    da_rede = {linha.foto: para_selecao(linha.cldice) for linha in rede}
    if set(do_frangi) != set(da_rede) or len(do_frangi) != len(frangi):
        raise ValueError("A rede e o Frangi devem ter as mesmas fotos, sem repetição.")
    return {foto: do_frangi[foto] - da_rede[foto] for foto in da_rede}
