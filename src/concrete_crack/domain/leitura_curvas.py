"""Regras de leitura das curvas de aprendizado, conforme a A79.

Funções puras, sem disco e sem torch. Recebem as linhas por época de cada seed
e o clDice final de cada uma, e devolvem declarações: overfitting, treino
curto, platô alto, rede que não supera o Frangi em pé de igualdade,
instabilidade entre seeds e saúde numérica. Nenhuma declaração muda o treino,
a escolha do checkpoint ou a Sprint 4; elas vão para o registro e para a
análise de erros.

As épocas são contadas a partir de 1, como no texto da A79: D(30) é o Dice de
validação da última época de um treino de 30.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

# Folga para comparações de ponto flutuante nos limites das regras.
TOLERANCIA = 1e-12

TREINO_CURTO = "treino curto"
PLATO_ALTO = "platô alto"
NAO_IDENTIFICADA = "causa não identificada pelas curvas"


@dataclass(frozen=True, slots=True)
class ParametrosLeitura:
    """Os números das regras, vindos de ``REGRAS`` (A79).

    Attributes:
        queda_minima: Menor variação do Dice tratada como mudança.
        distancia_minima_pico_fim: Épocas mínimas entre o pico e o fim.
        epocas_pico_tardio: O pico entre estas últimas épocas é tardio.
        janela_treino_curto: Épocas finais em que se mede a subida do Dice.
        janela_plato: Épocas finais em que se mede a queda da perda.
        queda_relativa_plato: Queda relativa abaixo da qual a perda parou.
        cldice_referencia: Melhor clDice do Frangi sem limpeza.
        amplitude_maxima: Amplitude do clDice final acima da qual há
            instabilidade entre seeds.
    """

    queda_minima: float
    distancia_minima_pico_fim: int
    epocas_pico_tardio: int
    janela_treino_curto: int
    janela_plato: int
    queda_relativa_plato: float
    cldice_referencia: float
    amplitude_maxima: float


@dataclass(frozen=True, slots=True)
class LeituraSeed:
    """As declarações das regras 1, 2, do platô e da 5 para um treino.

    Attributes:
        epoca_pico: Época do maior Dice de validação (empate: a mais cedo).
        dice_pico: O maior Dice de validação.
        queda_apos_pico: Dice do pico menos o Dice da última época.
        overfitting: Regra 1.
        treino_curto: Regra 2.
        plato_alto: Perda de treino parada na janela do platô.
        instabilidade_numerica: Regra 5: houve passo com perda não finita.
    """

    epoca_pico: int
    dice_pico: float
    queda_apos_pico: float
    overfitting: bool
    treino_curto: bool
    plato_alto: bool
    instabilidade_numerica: bool


@dataclass(frozen=True, slots=True)
class LeituraConfiguracao:
    """As declarações das regras 3 e 4 para as seeds de uma configuração.

    Attributes:
        seeds: A leitura de cada seed, na ordem recebida.
        cldice_medio: Média do clDice de validação final das seeds.
        amplitude_cldice: Maior menos menor clDice final entre as seeds.
        nao_supera_frangi: Regra 3.
        rotulo_frangi: Causa provável quando a regra 3 vale: o rótulo que vale
            na maioria das seeds, ou "causa não identificada pelas curvas";
            ``None`` quando a regra 3 não vale.
        instavel: Regra 4.
    """

    seeds: tuple[LeituraSeed, ...]
    cldice_medio: float
    amplitude_cldice: float
    nao_supera_frangi: bool
    rotulo_frangi: str | None
    instavel: bool


def ler_seed(
    dice_validacao: Sequence[float],
    perda_treino: Sequence[float],
    passos_nao_finitos: Sequence[int],
    parametros: ParametrosLeitura,
) -> LeituraSeed:
    """Aplica as regras 1, 2, do platô e 5 às curvas de um treino.

    Args:
        dice_validacao: D(e), uma por época, em ordem.
        perda_treino: P(e), uma por época, em ordem; positivas.
        passos_nao_finitos: Passos com perda não finita fora dos pulados pelo
            GradScaler, um número por época.
        parametros: Os números das regras.

    Returns:
        As declarações do treino.

    Raises:
        ValueError: Se as listas tiverem tamanhos diferentes, forem curtas
            demais para as janelas, ou tiverem valores fora do domínio.
    """
    n = len(dice_validacao)
    if len(perda_treino) != n or len(passos_nao_finitos) != n:
        raise ValueError("As curvas precisam ter uma linha por época, todas iguais.")
    janelas = (
        parametros.distancia_minima_pico_fim,
        parametros.epocas_pico_tardio,
        parametros.janela_treino_curto,
        parametros.janela_plato,
    )
    if n <= max(janelas):
        raise ValueError("O treino tem menos épocas do que as janelas das regras.")
    if any(not 0 <= d <= 1 for d in dice_validacao):
        raise ValueError("O Dice de validação deve estar em [0, 1].")
    if any(p <= 0 for p in perda_treino) or any(k < 0 for k in passos_nao_finitos):
        raise ValueError("As perdas devem ser positivas e as contagens, >= 0.")

    def dice(epoca: int) -> float:
        return dice_validacao[epoca - 1]

    def perda(epoca: int) -> float:
        return perda_treino[epoca - 1]

    pico = 1 + max(range(n), key=lambda i: (dice_validacao[i], -i))
    queda = dice(pico) - dice(n)
    overfitting = (
        pico <= n - parametros.distancia_minima_pico_fim
        and queda >= parametros.queda_minima - TOLERANCIA
        and perda(n) < perda(pico)
    )
    subida = dice(n) - dice(n - parametros.janela_treino_curto)
    treino_curto = (
        pico > n - parametros.epocas_pico_tardio
        and subida >= parametros.queda_minima - TOLERANCIA
    )
    inicio_plato = perda(n - parametros.janela_plato)
    plato_alto = (inicio_plato - perda(n)) / inicio_plato < (
        parametros.queda_relativa_plato
    )
    return LeituraSeed(
        epoca_pico=pico,
        dice_pico=dice(pico),
        queda_apos_pico=queda,
        overfitting=overfitting,
        treino_curto=treino_curto,
        plato_alto=plato_alto,
        instabilidade_numerica=sum(passos_nao_finitos) > 0,
    )


def ler_configuracao(
    seeds: Sequence[LeituraSeed],
    cldice_finais: Sequence[float],
    parametros: ParametrosLeitura,
) -> LeituraConfiguracao:
    """Aplica as regras 3 e 4 às seeds de uma configuração.

    Args:
        seeds: A leitura de cada seed (``ler_seed``).
        cldice_finais: O clDice de validação do checkpoint final de cada seed,
            na mesma ordem.
        parametros: Os números das regras.

    Returns:
        As declarações da configuração.

    Raises:
        ValueError: Se não houver seeds, os tamanhos diferirem ou algum
            clDice estiver fora de [0, 1].
    """
    if not seeds or len(seeds) != len(cldice_finais):
        raise ValueError("É preciso um clDice final por seed, e pelo menos uma.")
    if any(not 0 <= c <= 1 for c in cldice_finais):
        raise ValueError("O clDice final deve estar em [0, 1].")
    medio = sum(cldice_finais) / len(cldice_finais)
    amplitude = max(cldice_finais) - min(cldice_finais)
    nao_supera = medio <= parametros.cldice_referencia
    rotulo = None
    if nao_supera:
        rotulos = Counter(
            TREINO_CURTO if s.treino_curto else PLATO_ALTO if s.plato_alto else None
            for s in seeds
        )
        maioria = [r for r, k in rotulos.items() if r and k > len(seeds) / 2]
        rotulo = maioria[0] if maioria else NAO_IDENTIFICADA
    return LeituraConfiguracao(
        seeds=tuple(seeds),
        cldice_medio=medio,
        amplitude_cldice=amplitude,
        nao_supera_frangi=nao_supera,
        rotulo_frangi=rotulo,
        instavel=amplitude > parametros.amplitude_maxima,
    )
