"""Gravação e leitura do registro de uma execução em JSON (A79, A6).

Um JSON por execução, com o nome ``<experiment_id>.json``: commitado em
``experiments/`` quando planejado e no fim; durante o treino, regravado no
Drive a cada época pela gravação conferida (A77). A leitura reconstrói os
blocos pelo domínio, o que recalcula o hash das regras sobre a cópia, confere
o resultado contra a escolha final e exige de cada status os seus blocos. As
duas durações são gravadas para leitura humana e conferidas na volta.

Os campos da escolha final acrescentados pela A90 faltam nos registros do S1:
a leitura os aceita ausentes, e a gravação os omite quando não existem, para
um registro antigo voltar ao disco com os mesmos bytes.
"""

import json
from dataclasses import asdict
from pathlib import Path

from ..domain.cabecalho_execucao import (
    Ambiente,
    AmbienteEscolha,
    Plano,
    RegistroExecucao,
    Resultado,
    conferir_completude,
    duracao_epocas_s,
    duracao_parede_s,
)
from ..domain.candidatos import Candidato, Finalista
from ..domain.registro_execucao import Andamento, EventoRetomada, LinhaEpoca
from .gravacao_conferida import gravar_conferido


def _finalista_em_dict(finalista: Finalista) -> dict:
    dados = {
        "epoca": finalista.candidato.epoca,
        "dice": finalista.candidato.dice,
        "limiar": finalista.candidato.limiar,
        "cldice": finalista.cldice,
    }
    if finalista.completo:
        dados["dice_previsao"] = finalista.dice_previsao
        dados["limiar_cldice"] = finalista.limiar_cldice
    return dados


def registro_em_dict(registro: RegistroExecucao) -> dict:
    """Converte o registro no dicionário do JSON.

    Raises:
        ValueError: Se o registro não estiver completo para o seu status.
    """
    conferir_completude(registro)
    resultado = None
    if registro.resultado is not None:
        resultado = asdict(registro.resultado)
        resultado["finalistas"] = [
            _finalista_em_dict(f) for f in registro.resultado.finalistas
        ]
        if registro.resultado.ambiente_escolha is None:
            del resultado["ambiente_escolha"]
    plano = asdict(registro.plano)
    if "escalas_treino" not in registro.plano.regras:
        del plano["escala"]
    return {
        "status": registro.andamento.status,
        "plano": plano,
        "ambiente": None if registro.ambiente is None else asdict(registro.ambiente),
        "resultado": resultado,
        "motivo": registro.motivo,
        "duracoes": {
            "epocas_s": duracao_epocas_s(registro),
            "parede_s": duracao_parede_s(registro),
        },
        "epocas": [asdict(linha) for linha in registro.andamento.epocas],
        "retomadas": [asdict(evento) for evento in registro.andamento.retomadas],
    }


def registro_de_dict(conteudo: dict) -> RegistroExecucao:
    """Reconstrói o registro, com todas as conferências do domínio.

    Raises:
        ValueError: Se algum bloco for inválido, o status não tiver os seus
            blocos, ou as durações gravadas não baterem com as calculadas.
        KeyError: Se faltar um campo.
    """
    plano = conteudo["plano"]
    if "escalas_treino" in plano["regras"] and "escala" not in plano:
        raise ValueError("O plano não diz a escala do treino (A105).")
    resultado = None
    if conteudo["resultado"] is not None:
        bruto = dict(conteudo["resultado"])
        bruto["finalistas"] = tuple(
            Finalista(
                Candidato(f["epoca"], f["dice"], f["limiar"]),
                f["cldice"],
                f.get("dice_previsao"),
                f.get("limiar_cldice"),
            )
            for f in bruto["finalistas"]
        )
        if "ambiente_escolha" in bruto:
            bruto["ambiente_escolha"] = AmbienteEscolha(**bruto["ambiente_escolha"])
        resultado = Resultado(**bruto)
    registro = RegistroExecucao(
        plano=Plano(**plano),
        andamento=Andamento(
            status=conteudo["status"],
            epocas=tuple(LinhaEpoca(**linha) for linha in conteudo["epocas"]),
            retomadas=tuple(EventoRetomada(**e) for e in conteudo["retomadas"]),
        ),
        ambiente=(
            None if conteudo["ambiente"] is None else Ambiente(**conteudo["ambiente"])
        ),
        resultado=resultado,
        motivo=conteudo["motivo"],
    )
    conferir_completude(registro)
    calculadas = {
        "epocas_s": duracao_epocas_s(registro),
        "parede_s": duracao_parede_s(registro),
    }
    if conteudo["duracoes"] != calculadas:
        raise ValueError("As durações gravadas não batem com as calculadas.")
    return registro


def _conferir_nome(registro: RegistroExecucao, caminho: Path) -> None:
    if caminho.name != f"{registro.plano.experiment_id}.json":
        raise ValueError(
            f"O arquivo deve se chamar {registro.plano.experiment_id}.json; "
            f"veio {caminho.name}."
        )


def gravar_registro(registro: RegistroExecucao, destino: Path) -> None:
    """Grava o registro com gravação conferida.

    Raises:
        ValueError: Se o registro estiver incompleto ou o nome não for o do
            ``experiment_id``.
        OSError: Se a releitura não conferir.
    """
    _conferir_nome(registro, destino)
    texto = json.dumps(registro_em_dict(registro), ensure_ascii=False, indent=2)
    gravar_conferido((texto + "\n").encode("utf-8"), destino)


def ler_registro(caminho: Path) -> RegistroExecucao:
    """Lê e confere um registro.

    Raises:
        ValueError: Se o registro for inválido, incompleto, editado à mão nas
            regras, ou o nome não for o do ``experiment_id``.
    """
    conteudo = json.loads(caminho.read_text(encoding="utf-8"))
    registro = registro_de_dict(conteudo)
    _conferir_nome(registro, caminho)
    return registro
