"""Lotes de uma época do treino, conforme a A72.

Função pura, sem disco. A cada época entram todos os tiles com fissura e um
sorteio sem repetição dos tiles vazios, na razão pré-registrada; cada lote leva
a mesma proporção dos dois tipos, o que elimina o lote todo vazio. O sorteio
usa o gerador da coordenada (seed do treino, época, propósito) da A76, e as
listas de entrada são ordenadas antes, para que o resultado não dependa da
ordem em que os tiles foram lidos.
"""

from collections.abc import Sequence

from .sementes import gerador_por_coordenada


def lotes_da_epoca(
    com_fissura: Sequence[str],
    vazios: Sequence[str],
    razao_vazios: float,
    tamanho_lote: int,
    seed: int,
    epoca: int,
    proposito: int,
) -> list[tuple[str, ...]]:
    """Monta os lotes de uma época do treino.

    Args:
        com_fissura: Identificadores dos tiles com pelo menos 1 pixel de
            fissura; todos entram na época.
        vazios: Identificadores dos tiles sem fissura, dos quais se sorteia
            ``razao_vazios`` × ``len(com_fissura)``.
        razao_vazios: Tiles vazios por tile com fissura
            (``REGRAS.razao_vazios_por_fissura``).
        tamanho_lote: Tiles por lote.
        seed: Semente do treino.
        epoca: Número da época, a partir de 1, como no registro do treino.
        proposito: Código do propósito "lotes" (``REGRAS.propositos_semente``),
            que fecha a tupla da semente.

    Returns:
        Os lotes, cada um com os tiles com fissura primeiro e os vazios
        depois, sempre na mesma proporção; o último pode ser menor.

    Raises:
        ValueError: Se as listas forem vazias, tiverem repetição ou tiles em
            comum; se a razão não dividir o lote em partes inteiras; se não
            houver vazios suficientes; ou se a época for menor que 1.
    """
    fissura = sorted(com_fissura)
    candidatos = sorted(vazios)
    if not fissura or not candidatos:
        raise ValueError("O treino precisa de tiles com fissura e de tiles vazios.")
    if len(set(fissura)) != len(fissura) or len(set(candidatos)) != len(candidatos):
        raise ValueError("Os identificadores dos tiles não podem se repetir.")
    if set(fissura) & set(candidatos):
        raise ValueError("Um tile não pode estar nas duas listas.")
    if epoca < 1:
        raise ValueError(f"A primeira época do treino é a 1, e não a {epoca}.")
    por_lote_fissura = tamanho_lote / (1 + razao_vazios)
    if por_lote_fissura < 1 or not por_lote_fissura.is_integer():
        raise ValueError(
            f"O lote de {tamanho_lote} não se divide na razão {razao_vazios}: "
            "cada lote precisa de um número inteiro de tiles de cada tipo."
        )
    k_fissura = int(por_lote_fissura)
    k_vazios = tamanho_lote - k_fissura
    n_vazios = round(razao_vazios * len(fissura))
    if n_vazios > len(candidatos):
        raise ValueError(
            f"Faltam vazios: a razão pede {n_vazios}, e há {len(candidatos)}."
        )
    gerador = gerador_por_coordenada(seed, proposito, epoca)
    ordem_fissura = gerador.permutation(len(fissura))
    sorteados = gerador.choice(len(candidatos), n_vazios, replace=False)
    lotes = []
    for i, inicio in enumerate(range(0, len(fissura), k_fissura)):
        parte_fissura = ordem_fissura[inicio : inicio + k_fissura]
        parte_vazios = sorteados[i * k_vazios : (i + 1) * k_vazios]
        lotes.append(
            tuple(fissura[j] for j in parte_fissura)
            + tuple(candidatos[j] for j in parte_vazios)
        )
    return lotes
