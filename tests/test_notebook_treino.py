"""Testes do notebook de treino (passo 10r, decisão 2).

Sem torch e sem Colab: rodam na job core. Como no ``test_notebook_sonda``, o
notebook não roda aqui; confere-se que ele chega limpo ao repositório e que
os comandos que ele chama existem com os mesmos subcomandos e argumentos.
"""

import ast
import importlib
import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "treino.ipynb"


def celulas_de_codigo() -> list[str]:
    conteudo = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in conteudo["cells"] if c["cell_type"] == "code"]


def comandos_do_projeto() -> list[tuple[str, list[str]]]:
    """As chamadas ``rodar("python", "-m", módulo, ...)``, com os argumentos.

    Os nomes de variáveis entram como ``"<valor>"``.
    """
    comandos = []
    for codigo in celulas_de_codigo():
        for no in ast.walk(ast.parse(codigo)):
            if not (isinstance(no, ast.Call) and getattr(no.func, "id", "") == "rodar"):
                continue
            partes = [
                a.value if isinstance(a, ast.Constant) else "<valor>" for a in no.args
            ]
            if partes[:2] == ["python", "-m"] and partes[2].startswith(
                "concrete_crack"
            ):
                comandos.append((partes[2], partes[3:]))
    return comandos


def test_notebook_sem_saidas_e_com_parametros_vazios() -> None:
    conteudo = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for celula in conteudo["cells"]:
        if celula["cell_type"] == "code":
            assert celula["outputs"] == [] and celula["execution_count"] is None
    parametros = celulas_de_codigo()[0]
    assert 'COMMIT = ""' in parametros and 'EXPERIMENT_ID = ""' in parametros
    assert "UNIDADES = 0.0" in parametros
    assert "ATE_EPOCA = 30" in parametros
    assert 'GPU_ESPERADA = "NVIDIA L4"' in parametros


def test_celulas_compilam_sem_magicas() -> None:
    for i, codigo in enumerate(celulas_de_codigo()):
        assert not any(
            linha.lstrip().startswith(("!", "%")) for linha in codigo.splitlines()
        )
        compile(codigo, f"célula {i}", "exec")


def test_notebook_chama_verificar_e_rodar_nessa_ordem() -> None:
    assert [(m, args[:1]) for m, args in comandos_do_projeto()] == [
        ("concrete_crack.presentation.dados", ["verificar"]),
        ("concrete_crack.presentation.treino", ["rodar"]),
    ]


@pytest.mark.parametrize(("modulo", "argumentos"), comandos_do_projeto())
def test_comandos_do_notebook_existem_com_os_mesmos_argumentos(
    modulo: str, argumentos: list[str], capsys
) -> None:
    main = importlib.import_module(modulo).main
    with pytest.raises(SystemExit) as saida:
        main([argumentos[0], "--help"])
    assert saida.value.code == 0
    ajuda = capsys.readouterr().out
    for argumento in argumentos[1:]:
        if argumento.startswith("--"):
            assert argumento in ajuda, f"{modulo} {argumentos[0]} não tem {argumento}"
