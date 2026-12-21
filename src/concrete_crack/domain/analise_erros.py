"""A tabela por foto e a seleção das fotos da análise de erros (A84, A84a).

Funções puras, sem disco. A tabela leva, de cada foto, a precisão, o recall,
o Dice e o clDice tirados das contagens já guardadas; uma métrica sem
definição (por exemplo, a precisão de uma foto em que nada foi previsto) fica
``None`` na tabela e conta como 0 na seleção (A84a). A seleção forma os seis
grupos da A84 (item 3), com empate decidido pelo nome da foto, e devolve a
união sem repetição, cada foto com os seus grupos de origem. O Frangi da
comparação é a melhor configuração sem limpeza da grade da A66, a mesma que
deu a referência da A79 (regra 3).

O painel de erros (A84, item 4; A84b) põe a foto pura ao lado da foto com os
acertos em verde, os excessos (FP) em vermelho e as faltas (FN) em azul,
separados por uma faixa cinza; o teste de subajuste resume o Dice médio por
foto no treino contra o mínimo da A84 (item 5).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .agregacao import ImagemAvaliada, resumir
from .grade import ConfiguracaoFrangi
from .metricas import cldice_de_contagens, dice, precisao, recall
from .painel import montar_painel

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


COR_VP = (0, 200, 0)
COR_FP = (255, 0, 0)
COR_FN = (0, 80, 255)
COR_SEPARADOR_ERROS = (128, 128, 128)


def colorir_erros(
    foto: np.ndarray, previsao: np.ndarray, gabarito: np.ndarray
) -> np.ndarray:
    """A foto com VP em verde, FP em vermelho e FN em azul, cor sólida.

    Raises:
        ValueError: Se a foto não for RGB uint8 ou as máscaras não forem
            booleanas do tamanho dela.
    """
    if foto.dtype != np.uint8 or foto.ndim != 3 or foto.shape[2] != 3:
        raise ValueError("A foto precisa ser RGB uint8.")
    for mascara in (previsao, gabarito):
        if mascara.dtype != np.bool_ or mascara.shape != foto.shape[:2]:
            raise ValueError("As máscaras devem ser booleanas, do tamanho da foto.")
    colorida = foto.copy()
    colorida[previsao & gabarito] = COR_VP
    colorida[previsao & ~gabarito] = COR_FP
    colorida[~previsao & gabarito] = COR_FN
    return colorida


def painel_de_erros(
    foto: np.ndarray,
    previsao: np.ndarray,
    gabarito: np.ndarray,
    largura_separador: int,
) -> np.ndarray:
    """A foto pura e a foto colorida, lado a lado, com a faixa cinza."""
    return montar_painel(
        foto,
        colorir_erros(foto, previsao, gabarito),
        largura_separador,
        COR_SEPARADOR_ERROS,
    )


@dataclass(frozen=True, slots=True)
class ResultadoSubajuste:
    """O teste de subajuste da A84 (item 5).

    Attributes:
        n_fotos: Fotos do treino medidas.
        dice_medio: Dice médio por foto, no recorte da A63.
        cldice_medio: clDice médio por foto, só informativo.
        dice_minimo: O mínimo pré-registrado.
        subajuste: Se o Dice médio ficou abaixo do mínimo.
    """

    n_fotos: int
    dice_medio: float
    cldice_medio: float | None
    dice_minimo: float
    subajuste: bool


def resumir_subajuste(
    avaliadas: Sequence[ImagemAvaliada], dice_minimo: float
) -> ResultadoSubajuste:
    """Aplica a regra do subajuste às fotos do treino num limiar.

    Raises:
        ValueError: Sem fotos, ou se nenhuma tiver o Dice definido.
    """
    if not avaliadas:
        raise ValueError("O teste de subajuste precisa de fotos.")
    resumo = resumir(avaliadas)
    if resumo.dice.valor is None:
        raise ValueError("Nenhuma foto do treino tem o Dice definido.")
    return ResultadoSubajuste(
        n_fotos=len(avaliadas),
        dice_medio=resumo.dice.valor,
        cldice_medio=resumo.cldice.valor,
        dice_minimo=dice_minimo,
        subajuste=resumo.dice.valor < dice_minimo,
    )


@dataclass(frozen=True, slots=True)
class LeituraErros:
    """As regras da A84 (item 6) aplicadas ao julgamento.

    Attributes:
        contagem: Fotos com cada categoria, nas fotos julgadas.
        fina_no_menor_recall: Fotos do grupo de menor recall com a categoria
            de fissura fina.
        recall_grupo: Recall médio das fotos do grupo de menor recall.
        recall_geral: Recall médio por foto da seed mediana.
        peso_classe_entra: Se o peso maior da classe fissura entra.
        resnet34_entra: Se o encoder ResNet-34 entra (subajuste).
        achados_fp: Categorias de FP em pelo menos o mínimo de fotos do grupo
            de menor precisão; achados, sem experimento.
        erro_do_gabarito: Fotos com "possível erro do gabarito".
    """

    contagem: dict[str, int]
    fina_no_menor_recall: int
    recall_grupo: float
    recall_geral: float
    peso_classe_entra: bool
    resnet34_entra: bool
    achados_fp: tuple[str, ...]
    erro_do_gabarito: int


def ler_erros(
    selecionadas: Sequence[FotoSelecionada],
    categorias_de: Mapping[str, tuple[str, ...]],
    linhas: Sequence[LinhaFoto],
    subajuste: bool,
    categorias: Sequence[str],
    categoria_fina: str,
    categorias_fp: Sequence[str],
    categoria_gabarito: str,
    minimo_fotos: int,
    margem_recall: float,
) -> LeituraErros:
    """Aplica as regras de leitura da A84 (item 6) ao julgamento completo.

    Args:
        selecionadas: As fotos da seleção, com os grupos de origem.
        categorias_de: As categorias julgadas de cada foto da seleção.
        linhas: A tabela da seed mediana no limiar do S1, todas as fotos.
        subajuste: O resultado do teste de subajuste (A84, item 5).
        categorias: Todas as categorias, na ordem da rubrica.
        categoria_fina: A categoria "fissura fina".
        categorias_fp: As categorias de FP.
        categoria_gabarito: A categoria "possível erro do gabarito".
        minimo_fotos: Fotos de um grupo para uma categoria contar.
        margem_recall: Quanto o recall do grupo tem de ficar abaixo do geral.

    Raises:
        ValueError: Se faltar o julgamento de alguma foto da seleção, ou se
            uma foto do grupo de menor recall não estiver na tabela.
    """
    faltam = [f.foto for f in selecionadas if f.foto not in categorias_de]
    if faltam:
        raise ValueError(f"Fotos sem julgamento: {', '.join(faltam)}.")
    recall_de = {linha.foto: linha.recall for linha in linhas}
    menor_recall = [f.foto for f in selecionadas if MENOR_RECALL in f.grupos]
    menor_precisao = [f.foto for f in selecionadas if MENOR_PRECISAO in f.grupos]
    if any(foto not in recall_de for foto in menor_recall):
        raise ValueError("Há foto do grupo de menor recall fora da tabela.")
    contagem = {
        c: sum(1 for f in selecionadas if c in categorias_de[f.foto])
        for c in categorias
    }
    fina = sum(1 for foto in menor_recall if categoria_fina in categorias_de[foto])
    recall_grupo = sum(para_selecao(recall_de[f]) for f in menor_recall) / len(
        menor_recall
    )
    definidos = [r for r in recall_de.values() if r is not None]
    recall_geral = sum(definidos) / len(definidos)
    peso = fina >= minimo_fotos and recall_grupo < recall_geral - margem_recall
    achados = tuple(
        c
        for c in categorias_fp
        if sum(1 for foto in menor_precisao if c in categorias_de[foto]) >= minimo_fotos
    )
    return LeituraErros(
        contagem=contagem,
        fina_no_menor_recall=fina,
        recall_grupo=recall_grupo,
        recall_geral=recall_geral,
        peso_classe_entra=peso,
        resnet34_entra=subajuste,
        achados_fp=achados,
        erro_do_gabarito=contagem.get(categoria_gabarito, 0),
    )
