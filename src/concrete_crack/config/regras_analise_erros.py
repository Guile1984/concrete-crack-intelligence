"""Regras pré-registradas da análise de erros do S1 (3e; A84, passo 12a).

Ficam fora do ``REGRAS`` de propósito: os registros do S1 guardam o hash
``d4d15f29…`` do ``REGRAS``, e acrescentar campos a ele mudaria esse hash e
faria o ``escolher`` recusar os registros do S1 (A84). Desde a A93, as regras
novas entram numa versão nova do ``REGRAS``; estas continuam aqui, porque a 3e
já está encerrada com elas.

Alterar qualquer valor exige editar o teste de trava
(``tests/test_regras_analise_erros.py``) e registrar a decisão no NOTES.md.
"""

from dataclasses import dataclass

CATEGORIA_FINA = "fissura fina"
CATEGORIA_GABARITO = "possível erro do gabarito"

CATEGORIAS_FN = (
    CATEGORIA_FINA,
    "baixo contraste",
    "trecho interrompido",
    "junto à borda da foto",
)
CATEGORIAS_FP = (
    "junta, aresta ou borda de forma",
    "mancha, umidade ou eflorescência",
    "textura, agregado ou poro",
    "sombra ou iluminação",
    CATEGORIA_GABARITO,
)
CATEGORIAS_LARGURA = ("previsão mais larga", "previsão mais fina")
CATEGORIAS_OUTRAS = ("sem erro relevante", "outro")


@dataclass(frozen=True, slots=True)
class RegrasAnaliseErros:
    """Os números e as categorias da 3e, decididos antes de ver as fotos.

    Attributes:
        tamanho_grupo: Fotos em cada grupo da seleção (A84, item 3).
        seed_amostra_treino: Semente do sorteio das fotos do treino no teste
            de subajuste (A84, item 5).
        n_fotos_treino: Fotos do treino no teste de subajuste.
        dice_minimo_treino: Abaixo deste Dice médio no treino, é subajuste.
        fotos_minimas_categoria: Fotos de um grupo com a mesma categoria para
            ela contar como sistemática (A84, item 6).
        margem_recall: Quanto o recall médio do grupo de menor recall tem de
            ficar abaixo do recall médio geral (A84, item 6).
        categorias_fn: Categorias de falso negativo.
        categorias_fp: Categorias de falso positivo.
        categorias_largura: Categorias de largura (R16).
        categorias_outras: Sem erro relevante e outro.
        seed_ordem_julgamento: Semente da ordem cega do julgamento (A84c).
    """

    tamanho_grupo: int = 5
    seed_amostra_treino: int = 20261220
    n_fotos_treino: int = 69
    dice_minimo_treino: float = 0.90
    fotos_minimas_categoria: int = 3
    margem_recall: float = 0.05
    categorias_fn: tuple[str, ...] = CATEGORIAS_FN
    categorias_fp: tuple[str, ...] = CATEGORIAS_FP
    categorias_largura: tuple[str, ...] = CATEGORIAS_LARGURA
    categorias_outras: tuple[str, ...] = CATEGORIAS_OUTRAS
    seed_ordem_julgamento: int = 20261221

    def __post_init__(self) -> None:
        """Recusa valores incoerentes entre si."""
        if not 0 < self.fotos_minimas_categoria <= self.tamanho_grupo:
            raise ValueError("A contagem mínima deve caber num grupo.")
        if not 0 < self.dice_minimo_treino < 1 or not 0 < self.margem_recall < 1:
            raise ValueError("O Dice mínimo e a margem devem ficar em (0, 1).")
        todas = self.categorias
        if len(set(todas)) != len(todas):
            raise ValueError("As categorias não podem se repetir.")

    @property
    def categorias(self) -> tuple[str, ...]:
        """Todas as categorias, na ordem de apresentação no julgamento."""
        return (
            self.categorias_fn
            + self.categorias_fp
            + self.categorias_largura
            + self.categorias_outras
        )


REGRAS_ERROS = RegrasAnaliseErros()
