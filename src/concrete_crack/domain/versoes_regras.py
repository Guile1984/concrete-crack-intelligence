"""Versões das regras pré-registradas: cada registro é lido com as suas (A93).

Uma versão nova herda todos os campos da anterior, com os mesmos valores, e só
acrescenta. O hash gravado no registro diz com qual versão ele rodou, e é com
ela que ele é lido, mesmo depois de nascer outra. Um hash que não é de
nenhuma versão é recusado.

Funções puras: o domínio não importa ``config``, e quem chama entrega as
versões, da mais antiga à atual.
"""

import dataclasses
from collections.abc import Sequence

from .identidade_execucao import hash_das_regras, texto_canonico


def conferir_versoes(versoes: Sequence[object]) -> None:
    """Exige que cada versão só acrescente campos à anterior.

    A comparação é a do texto canônico, a mesma do hash: 1 e 1.0 são valores
    diferentes.

    Args:
        versoes: As versões, da mais antiga à atual (dataclasses).

    Raises:
        ValueError: Se não houver versão, ou se alguma retirar um campo,
            alterar um valor ou não acrescentar nada.
    """
    if not versoes:
        raise ValueError("É preciso pelo menos uma versão das regras.")
    campos = [dataclasses.asdict(versao) for versao in versoes]
    for i, (antes, depois) in enumerate(zip(campos, campos[1:], strict=False)):
        numero = i + 2
        retirados = sorted(set(antes) - set(depois))
        if retirados:
            raise ValueError(
                f"A versão {numero} das regras retira {', '.join(retirados)}; "
                "uma versão nova só acrescenta campos (A93)."
            )
        alterados = sorted(
            nome
            for nome in antes
            if texto_canonico({nome: antes[nome]})
            != texto_canonico({nome: depois[nome]})
        )
        if alterados:
            raise ValueError(
                f"A versão {numero} das regras altera {', '.join(alterados)}; "
                "uma versão nova só acrescenta campos (A93)."
            )
        if len(depois) == len(antes):
            raise ValueError(f"A versão {numero} das regras não acrescenta nada.")


def versao_do_hash[Regras](hash_regras: str, versoes: Sequence[Regras]) -> Regras:
    """Acha a versão das regras com que um registro rodou.

    Args:
        hash_regras: O hash gravado no registro.
        versoes: As versões, da mais antiga à atual.

    Returns:
        A versão cujo hash é o do registro.

    Raises:
        ValueError: Se as versões forem inválidas ou nenhuma tiver o hash.
    """
    conferir_versoes(versoes)
    for versao in versoes:
        if hash_das_regras(dataclasses.asdict(versao)) == hash_regras:
            return versao
    raise ValueError(
        f"O hash das regras {hash_regras[:12]} não é de nenhuma das versões "
        f"conhecidas (1 a {len(versoes)}): o registro não pode ser lido com "
        "regras que não são as dele (A93)."
    )
