"""O que a escolha final registra (A90; A62, item 3; A78, item 2).

Sem torch: rodam na job core. Os números da seed 20261206 são os reais: o
Dice de época, medido sem sobreposição, está no registro; o refeito com 50%
saiu do cache da escolha, na revisão da Sprint 3 (A86, item 5).
"""

import dataclasses
from pathlib import Path

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.cabecalho_execucao import AmbienteEscolha
from concrete_crack.domain.candidatos import Candidato, Finalista, escolher_final
from concrete_crack.domain.escolha_final import MedidaCandidato, finalista_da_medida
from concrete_crack.infrastructure.registro_execucao_json import (
    gravar_registro,
    ler_registro,
)
from concrete_crack.presentation import treino
from test_treino_escolher import (
    AMBIENTE_ESCOLHA,
    ID,
    SALDO_DEPOIS,
    Fabrica,
    escolher,
    escolher_real,
    fotos,
    preparar,
)

RAIZ_REAL = Path(__file__).resolve().parents[1]
SEED_20261206 = (
    Finalista(Candidato(26, 0.90906, 0.55), 0.9422, 0.91005, 0.95),
    Finalista(Candidato(29, 0.90901, 0.55), 0.9435, 0.91161, 0.95),
    Finalista(Candidato(28, 0.90900, 0.55), 0.9445, 0.91233, 0.95),
)


def como_no_s1(finalista: Finalista) -> Finalista:
    return Finalista(finalista.candidato, finalista.cldice)


def test_a_ordem_usa_o_dice_refeito_com_a_sobreposicao_do_cldice() -> None:
    escolha = escolher_final(SEED_20261206)
    assert escolha.ordem_dice == escolha.ordem_cldice == (28, 29, 26)
    assert not escolha.ordem_difere
    antiga = escolher_final([como_no_s1(f) for f in SEED_20261206])
    assert antiga.ordem_dice == (26, 29, 28)
    assert antiga.ordem_difere
    assert antiga.vencedor.candidato == escolha.vencedor.candidato


def test_empate_no_cldice_e_decidido_pelo_dice_refeito() -> None:
    maior_na_epoca = Finalista(Candidato(4, 0.80, 0.45), 0.9, 0.70, 0.5)
    maior_refeito = Finalista(Candidato(6, 0.70, 0.45), 0.9, 0.75, 0.5)
    escolha = escolher_final([maior_na_epoca, maior_refeito])
    assert escolha.vencedor == maior_refeito


def test_medidas_diferentes_nao_se_misturam() -> None:
    misturados = [SEED_20261206[0], como_no_s1(SEED_20261206[1])]
    with pytest.raises(ValueError, match="ou nenhum"):
        escolher_final(misturados)
    with pytest.raises(ValueError, match="vêm juntos"):
        Finalista(Candidato(4, 0.8, 0.45), 0.9, dice_previsao=0.7)


def test_finalista_leva_o_dice_do_limiar_do_candidato() -> None:
    """O Dice é o de 0,45, o limiar do candidato, e não o maior da grade."""
    medida = MedidaCandidato(
        Candidato(4, 0.8, 0.45), (0.5, 0.6, 0.9), 2, 0.75, (0.71, 0.72, 0.73)
    )
    finalista = finalista_da_medida(medida, (0.25, 0.45, 0.75))
    assert finalista.dice_previsao == 0.72
    assert (finalista.cldice, finalista.limiar_cldice) == (0.9, 0.75)
    with pytest.raises(ValueError, match="não é da grade"):
        finalista_da_medida(medida, (0.25, 0.50, 0.75))


@pytest.mark.parametrize("seed", REGRAS.seeds_treino)
def test_registro_do_s1_lido_e_regravado_tem_os_mesmos_bytes(
    tmp_path: Path, seed: int
) -> None:
    original = RAIZ_REAL / "experiments" / f"s1_seed{seed}.json"
    registro = ler_registro(original)
    assert registro.resultado.ambiente_escolha is None
    assert not any(f.completo for f in registro.resultado.finalistas)
    gravar_registro(registro, tmp_path / original.name)
    assert (tmp_path / original.name).read_bytes() == original.read_bytes()


def test_escolha_nova_grava_os_campos_e_exige_os_dois_blocos(tmp_path: Path) -> None:
    raiz, copia = preparar(tmp_path)
    escolher(raiz, ID, copia, SALDO_DEPOIS, fabrica=Fabrica(), fotos=fotos())
    lido = ler_registro(treino.caminho_registro_execucao(raiz, ID)).resultado
    assert lido.ambiente_escolha == AMBIENTE_ESCOLHA
    assert all(f.completo for f in lido.finalistas)
    with pytest.raises(ValueError, match="vêm juntos"):
        dataclasses.replace(lido, ambiente_escolha=None)


@pytest.mark.parametrize(
    ("mudanca", "trecho"),
    [
        ({"commit": "abc"}, "commit deve ter 40 caracteres"),
        ({"arvore_src": "abc"}, "árvore de src/ deve ter 40 caracteres"),
        ({"precisao": "float64"}, "precisão"),
        ({"sobreposicao": 1.0}, "sobreposição"),
        ({"versoes": {"numpy": "2.5.4"}}, "scikit-image"),
    ],
)
def test_ambiente_da_escolha_incompleto_e_recusado(mudanca: dict, trecho: str) -> None:
    with pytest.raises(ValueError, match=trecho):
        dataclasses.replace(AMBIENTE_ESCOLHA, **mudanca)


def test_ambiente_desta_maquina(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(treino, "commit_do_codigo", lambda raiz: "f" * 40)
    monkeypatch.setattr(treino, "arvore_do_codigo", lambda raiz: "c" * 40)
    monkeypatch.setattr(treino.importlib.metadata, "version", lambda nome: f"v-{nome}")
    ambiente = treino.ambiente_da_escolha(tmp_path)
    assert isinstance(ambiente, AmbienteEscolha)
    assert (ambiente.commit, ambiente.precisao) == ("f" * 40, "float32")
    assert ambiente.arvore_src == "c" * 40
    assert ambiente.sobreposicao == REGRAS.sobreposicao_previsao == 0.5
    assert list(ambiente.versoes) == [
        "python",
        "numpy",
        "scipy",
        "scikit-image",
        "pillow",
        "torch",
        "torchvision",
    ]


def test_codigo_por_commitar_e_recusado_antes_de_prever(
    tmp_path: Path, monkeypatch
) -> None:
    class FabricaProibida(Fabrica):
        def segmentador(self, candidato):
            raise AssertionError("não deveria prever")

    def recusar(raiz):
        raise RuntimeError("mudanças em src/")

    monkeypatch.setattr(treino, "commit_do_codigo", recusar)
    raiz, copia = preparar(tmp_path)
    with pytest.raises(RuntimeError, match="mudanças em src/"):
        escolher_real(
            raiz, ID, copia, SALDO_DEPOIS, fabrica=FabricaProibida(), fotos=fotos()
        )
