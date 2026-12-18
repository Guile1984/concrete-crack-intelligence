"""As medições da sonda e as regras de decisão da A80 (Sprint 3c, commit 10.3a).

Puro: recebe números já medidos e devolve as decisões, sem GPU, torch ou
arquivos. As regras são as da A80, item 3:

- determinismo: o hash dos pesos da R2 igual ao da R1;
- retomada (informativo): o hash da R3 igual ao da R1;
- precisão: a mista fica se a R1 não tiver passo não finito e a mediana do
  passo da R5 (float32) dividida pela da R1 for pelo menos o ganho mínimo;
- memória: o pico da R1 até a fração máxima da memória da GPU;
- leitura: a fração do tempo dos passos da R1 gasta lendo os tiles, a partir
  da qual entra a leitura antecipada;
- GPU: a de menor custo previsto, salvo empate, vencido pela preferida;
- divergência (parte 2): passo não finito ou perda média da época 2 maior ou
  igual à da época 1.

As medianas servem às comparações; as médias, ao orçamento (passo 10e,
decisão 2). A previsão conta uma sessão, e portanto uma geração de tiles, por
treino (passo 10e, decisão 6). ``decidir`` junta tudo: avalia cada GPU,
escolhe uma e lista o que, na escolhida, contraria as regras (passo 10l,
decisão 3). ``avaliar_epocas`` faz o mesmo com as épocas reais da parte 2:
divergência, época medida contra a estimada e o orçamento refeito com a época
medida (passo 10w, decisão 3).
"""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .registro_execucao import LinhaEpoca

FLOAT32 = "float32"
NOMES_CORRIDAS = ("R1", "R2", "R3", "R4", "R5")
SEGUNDOS_POR_HORA = 3600


def _exigir_tempos(tempos: Sequence[float], nome: str) -> None:
    if len(tempos) < 2:
        raise ValueError(f"{nome} precisa de pelo menos 2 passos medidos.")
    if not all(math.isfinite(t) and t >= 0 for t in tempos):
        raise ValueError(f"{nome} tem tempo negativo ou não finito.")


@dataclass(frozen=True, slots=True)
class Corrida:
    """Uma corrida curta da sonda, só com os passos medidos (sem aquecimento).

    Attributes:
        precisao: A precisão da corrida.
        deterministico: Se o modo determinístico estava ligado.
        segundos_leitura: Tempo de ler os tiles e montar o lote, por passo.
        segundos_gpu: Tempo do passo de treino, sincronizado, por passo.
        pico_memoria_bytes: Pico de memória da GPU na corrida.
        passos_nao_finitos: Passos com perda não finita.
        hash_pesos: SHA-256 de todos os tensores no fim da corrida.
    """

    precisao: str
    deterministico: bool
    segundos_leitura: tuple[float, ...]
    segundos_gpu: tuple[float, ...]
    pico_memoria_bytes: int
    passos_nao_finitos: int
    hash_pesos: str

    def __post_init__(self) -> None:
        """Recusa tempos desencontrados, negativos ou não finitos."""
        _exigir_tempos(self.segundos_leitura, "A leitura")
        _exigir_tempos(self.segundos_gpu, "A GPU")
        if len(self.segundos_leitura) != len(self.segundos_gpu):
            raise ValueError("Leitura e GPU devem ter o mesmo número de passos.")
        if self.pico_memoria_bytes < 0 or self.passos_nao_finitos < 0:
            raise ValueError("Memória e contagens não podem ser negativas.")

    @property
    def segundos_passo(self) -> tuple[float, ...]:
        """Leitura mais GPU, passo a passo."""
        return tuple(
            leitura + gpu
            for leitura, gpu in zip(
                self.segundos_leitura, self.segundos_gpu, strict=True
            )
        )

    @property
    def mediana_passo(self) -> float:
        """A mediana do tempo do passo, para as comparações."""
        return statistics.median(self.segundos_passo)

    @property
    def media_passo(self) -> float:
        """A média do tempo do passo, para o orçamento."""
        return math.fsum(self.segundos_passo) / len(self.segundos_passo)

    @property
    def fracao_leitura(self) -> float:
        """A fração do tempo total dos passos gasta lendo os tiles."""
        total = math.fsum(self.segundos_passo)
        return math.fsum(self.segundos_leitura) / total if total > 0 else 0.0


@dataclass(frozen=True, slots=True)
class MedicaoSonda:
    """Tudo o que a parte 1 da sonda mede numa GPU.

    Attributes:
        gpu: "L4" ou "T4".
        memoria_total_bytes: Memória total da GPU.
        taxa_unidades_hora: Taxa mostrada pelo Colab, digitada.
        segundos_tiles: Geração e conferência dos tiles numa máquina nova.
        segundos_validacao: Uma validação inteira (leitura, previsão e métricas).
        corridas: As cinco corridas, de "R1" a "R5".
    """

    gpu: str
    memoria_total_bytes: int
    taxa_unidades_hora: float
    segundos_tiles: float
    segundos_validacao: float
    corridas: Mapping[str, Corrida]

    def __post_init__(self) -> None:
        """Exige as cinco corridas e números positivos."""
        if tuple(sorted(self.corridas)) != NOMES_CORRIDAS:
            raise ValueError(
                f"A sonda precisa das corridas {', '.join(NOMES_CORRIDAS)}."
            )
        if self.memoria_total_bytes <= 0 or self.taxa_unidades_hora <= 0:
            raise ValueError("A memória e a taxa devem ser positivas.")
        if self.segundos_tiles < 0 or self.segundos_validacao < 0:
            raise ValueError("Os tempos não podem ser negativos.")
        r1 = self.corridas["R1"]
        if not r1.deterministico or self.corridas["R4"].deterministico:
            raise ValueError("A R1 é com o modo determinístico, e a R4 sem.")
        if self.corridas["R5"].precisao != FLOAT32:
            raise ValueError("A R5 é em float32.")


@dataclass(frozen=True, slots=True)
class AvaliacaoGpu:
    """As decisões da A80 para uma GPU, a partir da parte 1.

    Attributes:
        gpu: "L4" ou "T4".
        deterministico: Se o modo fica (hash da R2 igual ao da R1).
        retomada_identica: Se a R3 terminou igual à R1 (informativo).
        ganho_precisao: Mediana da R5 dividida pela da R1.
        precisao: A precisão que fica: a da GPU ou float32.
        custo_modo: Mediana da R1 dividida pela da R4 (informativo).
        memoria_ok: Se o pico da R1 cabe na fração máxima.
        leitura_paralela: Se a leitura antecipada em paralelo entra.
        segundos_epoca: Tempo previsto de uma época, com a validação.
        unidades_plano: Unidades previstas para os treinos do plano.
    """

    gpu: str
    deterministico: bool
    retomada_identica: bool
    ganho_precisao: float
    precisao: str
    custo_modo: float
    memoria_ok: bool
    leitura_paralela: bool
    segundos_epoca: float
    unidades_plano: float


def corrida_da_configuracao(
    medicao: MedicaoSonda, precisao: str, deterministico: bool
) -> Corrida:
    """A corrida que mediu a configuração escolhida.

    Float32 sem o modo não é medido; vale a R5 (float32 com o modo), que é a
    estimativa conservadora, porque o modo só pode custar tempo.
    """
    if precisao == FLOAT32:
        return medicao.corridas["R5"]
    return medicao.corridas["R1" if deterministico else "R4"]


def unidades_do_plano(
    segundos_epoca: float,
    segundos_tiles: float,
    taxa_unidades_hora: float,
    n_epocas: int,
    treinos: int,
) -> float:
    """Unidades previstas para os treinos, com uma sessão por treino.

    unidades = treinos × (épocas × época + tiles) ÷ 3600 × taxa
    """
    horas_por_treino = (n_epocas * segundos_epoca + segundos_tiles) / SEGUNDOS_POR_HORA
    return treinos * horas_por_treino * taxa_unidades_hora


def avaliar_gpu(
    medicao: MedicaoSonda,
    passos_por_epoca: int,
    n_epocas: int,
    treinos: int,
    ganho_minimo: float,
    fracao_maxima_memoria: float,
    fracao_maxima_leitura: float,
) -> AvaliacaoGpu:
    """Aplica as regras da A80, item 3, às medições de uma GPU."""
    c = medicao.corridas
    r1 = c["R1"]
    deterministico = c["R2"].hash_pesos == r1.hash_pesos
    ganho = c["R5"].mediana_passo / r1.mediana_passo
    mista_fica = r1.passos_nao_finitos == 0 and ganho >= ganho_minimo
    precisao = r1.precisao if mista_fica else FLOAT32
    escolhida = corrida_da_configuracao(medicao, precisao, deterministico)
    segundos_epoca = (
        passos_por_epoca * escolhida.media_passo + medicao.segundos_validacao
    )
    return AvaliacaoGpu(
        gpu=medicao.gpu,
        deterministico=deterministico,
        retomada_identica=c["R3"].hash_pesos == r1.hash_pesos,
        ganho_precisao=ganho,
        precisao=precisao,
        custo_modo=r1.mediana_passo / c["R4"].mediana_passo,
        memoria_ok=r1.pico_memoria_bytes
        <= fracao_maxima_memoria * medicao.memoria_total_bytes,
        leitura_paralela=r1.fracao_leitura >= fracao_maxima_leitura,
        segundos_epoca=segundos_epoca,
        unidades_plano=unidades_do_plano(
            segundos_epoca,
            medicao.segundos_tiles,
            medicao.taxa_unidades_hora,
            n_epocas,
            treinos,
        ),
    )


def escolher_gpu(
    unidades: Mapping[str, float], preferida: str, diferenca_empate: float
) -> str:
    """A GPU de menor custo previsto; diferença abaixo do empate vai à preferida.

    A diferença relativa é (custo da preferida − menor custo) ÷ menor custo.
    """
    if not unidades or any(u <= 0 for u in unidades.values()):
        raise ValueError("Os custos previstos devem existir e ser positivos.")
    mais_barata = min(unidades, key=lambda gpu: (unidades[gpu], gpu))
    if preferida not in unidades:
        return mais_barata
    diferenca = (unidades[preferida] - unidades[mais_barata]) / unidades[mais_barata]
    return preferida if diferenca < diferenca_empate else mais_barata


def cabe_no_orcamento(
    unidades_plano: float, unidades_gastas: float, teto: float, fracao_margem: float
) -> bool:
    """Se o plano mais o já gasto (a sonda) fica dentro da margem do teto."""
    return unidades_plano + unidades_gastas <= teto * fracao_margem


def divergiu(linhas: Sequence[LinhaEpoca]) -> bool:
    """A divergência da parte 2: passo não finito ou perda que não cai.

    Args:
        linhas: As linhas das épocas da parte 2, a partir da época 1.

    Raises:
        ValueError: Com menos de 2 épocas.
    """
    if len(linhas) < 2:
        raise ValueError("A divergência precisa de pelo menos 2 épocas.")
    if any(linha.passos_nao_finitos > 0 for linha in linhas):
        return True
    return linhas[1].perda_total >= linhas[0].perda_total


def segundos_medios_epoca(linhas: Sequence[LinhaEpoca]) -> float:
    """A média de treino mais validação das épocas da parte 2."""
    if not linhas:
        raise ValueError("Sem épocas para medir.")
    total = math.fsum(
        linha.segundos_treino + linha.segundos_validacao for linha in linhas
    )
    return total / len(linhas)


@dataclass(frozen=True, slots=True)
class CriteriosSonda:
    """Os valores da A80 e das regras que a decisão usa, tirados de ``REGRAS``.

    Attributes:
        passos_por_epoca: Lotes por época (1.056 no CCSD, A72).
        n_epocas: Épocas de um treino.
        treinos: Treinos previstos no plano.
        ganho_minimo: Ganho mínimo da precisão mista.
        fracao_maxima_memoria: Fração máxima da memória da GPU no pico.
        fracao_maxima_leitura: Fração da leitura que exige a leitura antecipada.
        gpu_preferida: A GPU que vence o empate.
        diferenca_empate: A diferença relativa abaixo da qual há empate.
        teto_unidades: O teto do projeto em unidades.
        fracao_margem: A fração do teto que a previsão pode ocupar.
        precisao_por_gpu: A precisão pré-registrada de cada GPU (A76).
        modo_deterministico: Se as regras ligam o modo determinístico (A76).
    """

    passos_por_epoca: int
    n_epocas: int
    treinos: int
    ganho_minimo: float
    fracao_maxima_memoria: float
    fracao_maxima_leitura: float
    gpu_preferida: str
    diferenca_empate: float
    teto_unidades: float
    fracao_margem: float
    precisao_por_gpu: Mapping[str, str]
    modo_deterministico: bool


@dataclass(frozen=True, slots=True)
class DecisaoSonda:
    """A escolha da GPU e as conferências contra as regras (A80, A81).

    Attributes:
        avaliacoes: A avaliação de cada GPU medida.
        gpu: A GPU escolhida.
        unidades_gastas: Unidades já gastas (a sonda).
        unidades_previstas: O plano na GPU escolhida mais o já gasto.
        cabe: Se a previsão cabe na margem do teto.
        contrariedades: O que, na GPU escolhida, contraria as regras e exige
            uma mudança pré-registrada antes do S1; vazio se nada.
    """

    avaliacoes: Mapping[str, AvaliacaoGpu]
    gpu: str
    unidades_gastas: float
    unidades_previstas: float
    cabe: bool
    contrariedades: tuple[str, ...]


def decidir(
    medicoes: Sequence[MedicaoSonda], criterios: CriteriosSonda, unidades_gastas: float
) -> DecisaoSonda:
    """Avalia cada GPU, escolhe uma e confere a escolha contra as regras.

    Raises:
        ValueError: Sem medições, com GPU repetida ou com gasto negativo.
    """
    gpus = [medicao.gpu for medicao in medicoes]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("A decisão precisa de uma medição por GPU, sem repetir.")
    if not math.isfinite(unidades_gastas) or unidades_gastas < 0:
        raise ValueError("O gasto deve ser finito e não negativo.")
    avaliacoes = {
        medicao.gpu: avaliar_gpu(
            medicao,
            criterios.passos_por_epoca,
            criterios.n_epocas,
            criterios.treinos,
            criterios.ganho_minimo,
            criterios.fracao_maxima_memoria,
            criterios.fracao_maxima_leitura,
        )
        for medicao in medicoes
    }
    gpu = escolher_gpu(
        {nome: a.unidades_plano for nome, a in avaliacoes.items()},
        criterios.gpu_preferida,
        criterios.diferenca_empate,
    )
    escolhida = avaliacoes[gpu]
    cabe = cabe_no_orcamento(
        escolhida.unidades_plano,
        unidades_gastas,
        criterios.teto_unidades,
        criterios.fracao_margem,
    )
    contrariedades = []
    if criterios.modo_deterministico and not escolhida.deterministico:
        contrariedades.append("o modo determinístico não reproduziu os pesos (A76)")
    if escolhida.precisao != criterios.precisao_por_gpu[gpu]:
        contrariedades.append(
            f"a precisão que fica é {escolhida.precisao}, e as regras dizem "
            f"{criterios.precisao_por_gpu[gpu]} (A76, A80)"
        )
    if not escolhida.memoria_ok:
        contrariedades.append("o pico de memória passa da fração máxima (A74, A80)")
    if not cabe:
        contrariedades.append("a previsão passa da margem do teto (A74, A76, A80)")
    return DecisaoSonda(
        avaliacoes=avaliacoes,
        gpu=gpu,
        unidades_gastas=unidades_gastas,
        unidades_previstas=escolhida.unidades_plano + unidades_gastas,
        cabe=cabe,
        contrariedades=tuple(contrariedades),
    )


@dataclass(frozen=True, slots=True)
class AvaliacaoEpocas:
    """A parte 2 da A80: as épocas reais e o orçamento refeito (passo 10w).

    Attributes:
        divergiu: Se houve passo não finito ou a perda da época 2 não caiu.
        perdas: A perda total de cada época, na ordem.
        passos_nao_finitos: Os passos não finitos somados nas épocas.
        segundos_epoca: A época medida: média de treino mais validação.
        segundos_epoca_estimada: A época que a parte 1 estimou na mesma GPU.
        razao_estimada_medida: A estimada dividida pela medida.
        segundos_passo: O treino da última época dividido pelos lotes.
        unidades_plano: Os treinos do plano com a época medida.
        unidades_gastas: Unidades já gastas (as duas partes da sonda).
        unidades_previstas: O plano mais o já gasto.
        cabe: Se a previsão cabe na margem do teto.
        contrariedades: O que contraria as regras e exige uma mudança
            pré-registrada antes do S1; vazio se nada.
    """

    divergiu: bool
    perdas: tuple[float, ...]
    passos_nao_finitos: int
    segundos_epoca: float
    segundos_epoca_estimada: float
    razao_estimada_medida: float
    segundos_passo: float
    unidades_plano: float
    unidades_gastas: float
    unidades_previstas: float
    cabe: bool
    contrariedades: tuple[str, ...]


def avaliar_epocas(
    linhas: Sequence[LinhaEpoca],
    medicao: MedicaoSonda,
    criterios: CriteriosSonda,
    unidades_gastas: float,
) -> AvaliacaoEpocas:
    """Aplica a parte 2 da A80 às épocas reais na GPU escolhida.

    A época medida troca a estimada; os tiles e a taxa continuam os da parte 1,
    que os mediu (passo 10w, decisão 2).

    Args:
        linhas: As linhas das épocas da parte 2, a partir da época 1.
        medicao: A parte 1 da sonda na mesma GPU.
        criterios: Os valores de ``REGRAS`` que a decisão usa.
        unidades_gastas: Unidades já gastas nas duas partes.

    Raises:
        ValueError: Com menos de 2 épocas, com épocas sem tempo ou com gasto
            negativo ou não finito.
    """
    if not math.isfinite(unidades_gastas) or unidades_gastas < 0:
        raise ValueError("O gasto deve ser finito e não negativo.")
    diverge = divergiu(linhas)
    segundos_epoca = segundos_medios_epoca(linhas)
    if segundos_epoca <= 0:
        raise ValueError("As épocas da parte 2 precisam de tempo positivo.")
    estimada = avaliar_gpu(
        medicao,
        criterios.passos_por_epoca,
        criterios.n_epocas,
        criterios.treinos,
        criterios.ganho_minimo,
        criterios.fracao_maxima_memoria,
        criterios.fracao_maxima_leitura,
    ).segundos_epoca
    unidades_plano = unidades_do_plano(
        segundos_epoca,
        medicao.segundos_tiles,
        medicao.taxa_unidades_hora,
        criterios.n_epocas,
        criterios.treinos,
    )
    cabe = cabe_no_orcamento(
        unidades_plano,
        unidades_gastas,
        criterios.teto_unidades,
        criterios.fracao_margem,
    )
    contrariedades = []
    if diverge:
        contrariedades.append(
            "houve passo não finito ou a perda da época 2 não caiu (A80, parte 2)"
        )
    if not cabe:
        contrariedades.append("a previsão passa da margem do teto (A74, A76, A80)")
    return AvaliacaoEpocas(
        divergiu=diverge,
        perdas=tuple(linha.perda_total for linha in linhas),
        passos_nao_finitos=sum(linha.passos_nao_finitos for linha in linhas),
        segundos_epoca=segundos_epoca,
        segundos_epoca_estimada=estimada,
        razao_estimada_medida=estimada / segundos_epoca,
        segundos_passo=linhas[-1].segundos_treino / criterios.passos_por_epoca,
        unidades_plano=unidades_plano,
        unidades_gastas=unidades_gastas,
        unidades_previstas=unidades_plano + unidades_gastas,
        cabe=cabe,
        contrariedades=tuple(contrariedades),
    )
