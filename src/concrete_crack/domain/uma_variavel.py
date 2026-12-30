"""Uma variável por vez entre um experimento e a sua referência (A105; R14).

Funções puras, sem disco. A configuração de treino de um plano é a cópia das
regras que ele leva mais a escala. Um campo que a versão das regras da
referência ainda não tinha entra com o valor a que equivalia no S1; os que não
mudam o treino ficam de fora. A diferença é calculada aqui, e não declarada por
quem planeja.
"""

from collections.abc import Collection, Mapping, Sequence

from .cabecalho_execucao import Plano, RegistroExecucao
from .identidade_execucao import texto_canonico
from .registro_execucao import CONCLUIDO

ESCALA = "escala"
NENHUMA = "nenhuma"


def configuracao_de_treino(
    plano: Plano, equivalentes: Mapping[str, object], fora: Collection[str]
) -> dict[str, object]:
    """Tudo o que define o treino de um plano, menos a seed.

    Args:
        plano: O plano.
        equivalentes: O valor, no S1, de cada campo posterior à versão 1.
        fora: Os campos novos que não mudam o treino.
    """
    completa = {**equivalentes, **plano.regras, ESCALA: plano.escala}
    return {nome: valor for nome, valor in completa.items() if nome not in fora}


def variaveis_diferentes(
    configuracao: Mapping[str, object], referencia: Mapping[str, object]
) -> list[str]:
    """Os campos em que duas configurações diferem, em ordem alfabética.

    A comparação é a do texto canônico, a mesma do hash das regras.
    """
    ausente = "ausente"
    return sorted(
        nome
        for nome in {*configuracao, *referencia}
        if texto_canonico({nome: configuracao.get(nome, ausente)})
        != texto_canonico({nome: referencia.get(nome, ausente)})
    )


def conferir_uma_variavel(
    plano: Plano,
    referencia: RegistroExecucao,
    equivalentes: Mapping[str, object],
    fora: Collection[str],
) -> None:
    """Recusa um plano que não mude exatamente o que declara mudar.

    Args:
        plano: O plano novo.
        referencia: O registro com que ele será comparado.
        equivalentes: Como em ``configuracao_de_treino``.
        fora: Como em ``configuracao_de_treino``.

    Raises:
        ValueError: Se a referência não estiver concluída; se mais de um campo
            diferir dela; se nada diferir, nem a seed; ou se a variável
            declarada não for a que mudou.
    """
    nome = referencia.plano.experiment_id
    if referencia.andamento.status != CONCLUIDO:
        raise ValueError(
            f"A referência {nome} está {referencia.andamento.status}; só um "
            "experimento concluído serve de referência."
        )
    diferentes = variaveis_diferentes(
        configuracao_de_treino(plano, equivalentes, fora),
        configuracao_de_treino(referencia.plano, equivalentes, fora),
    )
    if len(diferentes) > 1:
        raise ValueError(
            f"O plano difere de {nome} em {len(diferentes)} variáveis "
            f"({', '.join(diferentes)}); só uma por experimento (R14)."
        )
    if not diferentes and plano.seed == referencia.plano.seed:
        raise ValueError(f"O plano repete {nome}: nada muda, nem a seed.")
    mudou = diferentes[0] if diferentes else NENHUMA
    if plano.variavel_alterada != mudou:
        raise ValueError(
            f"A variável declarada é {plano.variavel_alterada!r}, e a que muda em "
            f"relação a {nome} é {mudou!r}."
        )


def conferir_quantidade(
    plano: Plano,
    outros: Sequence[Plano],
    do_s1: Plano,
    equivalentes: Mapping[str, object],
    fora: Collection[str],
    maximo: int,
) -> None:
    """Recusa a configuração que passar do limite de experimentos adicionais.

    Conta configurações, e não execuções: outra seed ou uma nova tentativa da
    mesma configuração não gasta o limite. As que falharam ou foram abandonadas
    contam, porque também foram olhadas.

    Args:
        plano: O plano novo.
        outros: Os planos de todos os treinos já registrados.
        do_s1: Um plano do S1, a configuração que não conta.
        equivalentes: Como em ``configuracao_de_treino``.
        fora: Como em ``configuracao_de_treino``.
        maximo: ``REGRAS.max_experimentos_adicionais``.

    Raises:
        ValueError: Se a quantidade passar do máximo.
    """

    def texto(p: Plano) -> str:
        return texto_canonico(configuracao_de_treino(p, equivalentes, fora))

    adicionais = {texto(p) for p in (plano, *outros)} - {texto(do_s1)}
    if len(adicionais) > maximo:
        raise ValueError(
            f"Seria a {len(adicionais)}ª configuração além do S1, e o limite "
            f"pré-registrado é {maximo}."
        )
