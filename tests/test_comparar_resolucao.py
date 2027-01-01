"""Testes do comando que compara a rede reduzida com a nativa (passo 16d; A108).

Sem torch: rodam na job core. As fotos são as do ``test_erro_borda``: duas, de
1.100 × 1.100 px, com uma fissura vertical de 5 px. A rede do S1 perde as 32
primeiras linhas dela. A reduzida de brinquedo muda em cada caso, para a resposta
certa ser conhecida antes.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import test_treino_ler_s1 as s1
from concrete_crack.config.caminhos import (
    caminho_grupos,
    caminho_manifesto_mapas,
    caminho_manifesto_mapas_s1,
    pasta_mapas_rede,
)
from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.regra_resolucao import SEM_DIFERENCA, julgar
from concrete_crack.infrastructure.registro_execucao_json import (
    gravar_registro,
    ler_registro,
)
from concrete_crack.infrastructure.registro_grupos_json import carregar_registro_grupos
from concrete_crack.presentation import comparar_resolucao as cr
from concrete_crack.presentation import mapas_rede, treino
from concrete_crack.presentation.analise_erros import (
    caminho_tabela_rede,
    ler_tabela_rede,
)
from concrete_crack.presentation.medicao_reducao import caminho_continuidade
from test_erro_borda import LADO, RAIZ_REAL, Rede, grandes
from test_treino_comando import AMBIENTE, planejar_sem_referencia
from test_treino_escolher import AMBIENTE_ESCOLHA, escolher, linhas_coerentes

E1 = "e1_escala2_seed20261205"
S1 = "s1_seed20261205"
OUTRA_S1 = "s1_seed20261207"


class Reduzida(s1.Fabrica):
    """Marca a fissura a partir de uma linha, com uma largura e um falso risco."""

    def __init__(self, perdidas: int = 32, sobra: int = 0, risco: float = 0) -> None:
        self.perdidas, self.sobra, self.risco = perdidas, sobra, risco

    def segmentador(self, candidato):
        return self

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        mapa = np.zeros(imagem.shape[:2], dtype=np.float32)
        mapa[:, 100:105] = self.risco
        colunas = slice(548 - self.sobra, 553 + self.sobra)
        mapa[self.perdidas :, colunas] = 0.98 if self.risco else 0.9
        return mapa


def concluir_e1(raiz: Path, fabrica, escala: int = 2, nome: str = E1) -> None:
    registro = planejar_sem_referencia(
        raiz, nome, REGRAS.seeds_treino[0], "h", "escala", S1, escala
    )
    andamento = rx.mudar_status(registro.andamento, rx.EM_EXECUCAO, REGRAS.n_epocas)
    andamento = dataclasses.replace(andamento, epocas=tuple(linhas_coerentes(30)))
    copia = raiz.parent / f"{nome}.json"
    gravar_registro(
        dataclasses.replace(registro, andamento=andamento, ambiente=AMBIENTE), copia
    )
    escolher(raiz, nome, copia, 190.0, fabrica=fabrica, fotos=grandes())


def gravar_mapas_e1(raiz: Path, fabrica, **trocas):
    ambiente = trocas.pop("ambiente", AMBIENTE_ESCOLHA)
    return mapas_rede.gravar_mapas_do_treino(
        raiz, trocas.pop("nome", E1), ambiente, fabrica, grandes(), **trocas
    )


@pytest.fixture(scope="module")
def raiz_do_s1(tmp_path_factory) -> Path:
    pasta = tmp_path_factory.mktemp("comparar")
    with pytest.MonkeyPatch.context() as troca:
        troca.setattr(s1, "fotos", grandes)
        raiz = s1.raiz_com_s1(pasta, [Rede()] * 3)
    mapas_rede.gravar_mapas_do_s1(raiz, AMBIENTE_ESCOLHA, Rede(), grandes())
    for caminho in (lambda r: caminho_grupos(r, "ccsd"), caminho_continuidade):
        caminho(raiz).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(caminho(RAIZ_REAL), caminho(raiz))
    return raiz


@pytest.fixture
def raiz(raiz_do_s1: Path, tmp_path: Path, monkeypatch) -> Path:
    copia = tmp_path / "projeto"
    shutil.copytree(raiz_do_s1, copia)
    monkeypatch.setattr(cr, "fotos_da_escolha", lambda _: grandes())
    return copia


def comparar(raiz: Path, fabrica) -> dict:
    concluir_e1(raiz, fabrica)
    gravar_mapas_e1(raiz, fabrica)
    assert cr.main([E1, S1, "--raiz", str(raiz)]) == 0
    return json.loads(cr.caminho_comparacao(raiz).read_text(encoding="utf-8"))


def test_reduzida_que_acha_tudo_substitui_a_nativa(raiz: Path, capsys) -> None:
    dados = comparar(raiz, Reduzida(perdidas=0))
    saida = capsys.readouterr().out
    assert "Veredito: a reduzida substitui a nativa, por enquanto" in saida
    assert saida.count("  cumpriu:") == 3 and "não cumpriu" not in saida
    assert dados["substitui"] and not dados["ensaio"]
    candidata, referencia = dados["candidata"], dados["referencia"]
    assert candidata["cldice"] == candidata["dice"] == 1.0
    perdido = 32 / LADO
    assert referencia["dice"] == pytest.approx(2 * (1 - perdido) / (2 - perdido))
    diferenca = dados["diferencas"]["dice"]["estimativa"]
    assert diferenca == pytest.approx(1 - referencia["dice"])


def test_mesma_rede_nas_duas_escalas_nao_tem_diferenca(raiz: Path, capsys) -> None:
    dados = comparar(raiz, Reduzida())
    assert dados["rotulo"] == "sem diferença relevante"
    assert dados["diferencas"]["cldice"]["estimativa"] == 0
    assert "  não cumpriu: ganho de clDice" in capsys.readouterr().out


def test_reduzida_que_perde_mais_fissura_perde(raiz: Path) -> None:
    dados = comparar(raiz, Reduzida(perdidas=200))
    assert dados["rotulo"] == "a nativa é melhor"
    assert dados["diferencas"]["cldice"]["superior"] < 0


def test_tracado_melhor_e_largura_pior_diz_que_so_o_dice_falhou(
    raiz: Path, capsys
) -> None:
    dados = comparar(raiz, Reduzida(perdidas=0, sobra=2))
    saida = capsys.readouterr().out
    assert dados["condicoes"] == {
        "ganho": True,
        "acima_de_zero": True,
        "dice_preservado": False,
    }
    assert dados["rotulo"] == "inconclusivo" and dados["so_o_dice_falhou"]
    assert "já perde 0.0195 de Dice" in saida
    candidata = dados["candidata"]
    assert candidata["dice"] == pytest.approx(2 * 5 / 14)
    assert candidata["complementares"]["f1_tolerante"] == 1.0


def test_cada_rede_usa_o_seu_limiar_na_grade_de_12(raiz: Path) -> None:
    """O falso risco, a 0,96, só some em 0,975, que a grade de 10 não tem."""
    dados = comparar(raiz, Reduzida(perdidas=0, risco=0.96))
    assert dados["candidata"]["limiar"] == 0.975
    assert dados["candidata"]["cldice"] == 1.0
    assert max(dados["candidata"]["cldice_por_limiar"][:10]) < 0.7
    assert dados["referencia"]["limiar"] == REGRAS.limiares_rede[0]
    assert not dados["candidata"]["limiar_na_ponta"]
    for lado in (dados["candidata"], dados["referencia"]):
        assert lado["cldice"] == max(lado["cldice_por_limiar"])
    tiles = dados["candidata"]["complementares"]["tiles"]
    assert tiles["alarmes"] == 0 and tiles["achados"] == tiles["positivos"] > 0


def test_o_relatorio_guarda_as_contagens_por_foto(raiz: Path) -> None:
    dados = comparar(raiz, Reduzida(perdidas=0))
    for lado in (dados["candidata"], dados["referencia"]):
        assert list(lado["fotos"]) == [nome for nome, _ in grandes()]
        for foto in lado["fotos"].values():
            assert sum(foto["pixels"]) == LADO**2
            assert len(foto["esqueletos"]) == len(foto["tolerancia"]) == 4
            assert sum(foto["tiles"][i] for i in (0, 2, 4)) == 9


def test_ensaio_com_o_s1_responde_sem_diferenca_e_nao_grava(raiz: Path, capsys) -> None:
    assert cr.main([OUTRA_S1, S1, "--raiz", str(raiz)]) == 0
    saida = capsys.readouterr().out
    assert "ENSAIO" in saida and "Veredito: sem diferença relevante" in saida
    assert not cr.caminho_comparacao(raiz).exists()


def test_pares_fora_da_regra_sao_recusados(raiz: Path, capsys) -> None:
    concluir_e1(raiz, Reduzida())
    for par in ([S1, S1], [E1, OUTRA_S1], [S1, E1], [E1, E1]):
        assert cr.main([*par, "--raiz", str(raiz)]) == 2
        assert "não é a comparação da A97" in capsys.readouterr().err


@pytest.mark.parametrize(
    "troca", [{"seed": 20261206}, {"variavel_alterada": "nenhuma"}, {"escala": 1}]
)
def test_plano_que_nao_e_o_da_a97_e_recusado(raiz: Path, troca: dict) -> None:
    concluir_e1(raiz, Reduzida())
    registro = ler_registro(treino.caminho_registro_execucao(raiz, E1))
    outro = dataclasses.replace(
        registro, plano=dataclasses.replace(registro.plano, **troca)
    )
    do_s1 = ler_registro(treino.caminho_registro_execucao(raiz, S1))
    assert not cr.e_ensaio(registro, do_s1)
    with pytest.raises(ValueError, match="não é a comparação"):
        cr.e_ensaio(outro, do_s1)


def test_treino_sem_escolha_ou_sem_mapas_e_recusado(raiz: Path, capsys) -> None:
    planejar_sem_referencia(raiz, E1, REGRAS.seeds_treino[0], "h", "escala", S1, 2)
    assert cr.main([E1, S1, "--raiz", str(raiz)]) == 2
    assert "não está concluído" in capsys.readouterr().err
    with pytest.raises(ValueError, match="não está concluído"):
        gravar_mapas_e1(raiz, Reduzida())
    treino.caminho_registro_execucao(raiz, E1).unlink()
    concluir_e1(raiz, Reduzida())
    assert cr.main([E1, S1, "--raiz", str(raiz)]) == 2
    assert f"mapas_rede_{E1}.json" in capsys.readouterr().err


def test_mapa_trocado_e_recusado(raiz: Path, capsys) -> None:
    alvo = sorted((pasta_mapas_rede(raiz) / OUTRA_S1).rglob("*.npy"))[0]
    dados = bytearray(alvo.read_bytes())
    dados[-1] ^= 1
    alvo.write_bytes(bytes(dados))
    assert cr.main([OUTRA_S1, S1, "--raiz", str(raiz)]) == 2
    assert "não é o do manifesto" in capsys.readouterr().err


def test_mapas_que_nao_refazem_o_registro_sao_recusados(raiz: Path, capsys) -> None:
    caminho = treino.caminho_registro_execucao(raiz, OUTRA_S1)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    for finalista in dados["resultado"]["finalistas"]:
        finalista["cldice"] -= 0.001
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    assert cr.main([OUTRA_S1, S1, "--raiz", str(raiz)]) == 2
    assert "o registro diz" in capsys.readouterr().err


def test_fotos_trocadas_no_manifesto_sao_recusadas(raiz: Path, monkeypatch) -> None:
    monkeypatch.setattr(cr, "fotos_da_escolha", lambda _: grandes()[::-1])
    assert cr.main([OUTRA_S1, S1, "--raiz", str(raiz)]) == 2


def test_mapas_de_um_treino_novo_tem_manifesto_proprio(raiz: Path) -> None:
    do_s1 = caminho_manifesto_mapas_s1(raiz).read_bytes()
    concluir_e1(raiz, Reduzida())
    # Outro código depois da escolha: o cache é lido com o ambiente dela.
    agora = dataclasses.replace(AMBIENTE_ESCOLHA, arvore_src="b" * 40)
    destino, _ = gravar_mapas_e1(raiz, Reduzida(), ambiente=agora)
    assert destino == caminho_manifesto_mapas(raiz, E1)
    dados = json.loads(destino.read_text(encoding="utf-8"))
    assert [v["experiment_id"] for v in dados["vencedores"]] == [E1]
    assert dados["arvore_src"] == "b" * 40
    assert caminho_manifesto_mapas_s1(raiz).read_bytes() == do_s1
    with pytest.raises(ValueError, match="é do S1"):
        gravar_mapas_e1(raiz, Rede(), nome=S1)


def test_mapas_do_treino_novo_tambem_tem_de_refazer_o_cache(raiz: Path) -> None:
    concluir_e1(raiz, Reduzida())
    with pytest.raises(ValueError, match="não reproduz o cache"):
        gravar_mapas_e1(raiz, Reduzida(perdidas=33))
    assert not caminho_manifesto_mapas(raiz, E1).exists()


def test_a_fabrica_padrao_recebe_a_escala_do_plano(raiz: Path, monkeypatch) -> None:
    concluir_e1(raiz, Reduzida())
    pedidas = []

    def fabrica(_, treino_pedido: str, escala: int):
        pedidas.append((treino_pedido, escala))
        return Reduzida()

    monkeypatch.setattr(mapas_rede, "fabrica_na_cpu", fabrica)
    monkeypatch.setattr(mapas_rede, "ambiente_da_escolha", lambda _: AMBIENTE_ESCOLHA)
    monkeypatch.setattr(mapas_rede, "fotos_da_escolha", lambda _: grandes())
    assert mapas_rede.main(["--raiz", str(raiz), "--treino", E1]) == 0
    assert pedidas == [(E1, 2)]


def test_o_ruido_entre_as_seeds_reais_do_s1_e_o_da_a97() -> None:
    """As notas versionadas por foto, da 3e, no limiar de maior clDice (0,85).

    É a resposta que o ensaio tem de dar: −0,0003 [−0,0024; +0,0016].
    """
    grupo_de = {
        foto: grupo[0]
        for grupo in carregar_registro_grupos(caminho_grupos(RAIZ_REAL, "ccsd")).grupos
        for foto in grupo
    }
    tabelas = {
        t.experiment_id: t for t in ler_tabela_rede(caminho_tabela_rede(RAIZ_REAL))
    }
    outra, base = tabelas[OUTRA_S1], tabelas[S1]
    assert outra.limiar_cldice == base.limiar_cldice == 0.85
    a, b = outra.no_limiar_cldice, base.no_limiar_cldice
    grupos = [grupo_de[linha.foto] for linha in a]
    cldice = cr.diferenca([x.cldice for x in a], [x.cldice for x in b], grupos)
    dice = cr.diferenca([x.dice for x in a], [x.dice for x in b], grupos)
    assert [round(v, 4) for v in dataclasses.astuple(cldice)] == [
        -0.0003,
        -0.0024,
        0.0016,
    ]
    assert [round(v, 4) for v in dataclasses.astuple(dice)] == [0.0006, -0.0017, 0.0030]
    assert julgar(cldice, dice, 0.005, 0.005).rotulo == SEM_DIFERENCA


def test_nota_definida_so_numa_das_redes_e_recusada() -> None:
    assert cr.diferenca([1.0, None], [0.5, None], ["a", "b"]).estimativa == 0.5
    with pytest.raises(ValueError, match="só numa das redes"):
        cr.diferenca([1.0, None], [0.5, 0.5], ["a", "b"])


def test_cache_de_outras_versoes_que_nao_as_do_registro_e_recusado(raiz: Path) -> None:
    """O cache encerrado é lido com as versões do registro (A95, item 4)."""
    concluir_e1(raiz, Reduzida())
    caminho = treino.caminho_registro_execucao(raiz, E1)
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    dados["resultado"]["ambiente_escolha"]["versoes"]["scikit-image"] = "0.27.0"
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    with pytest.raises(ValueError, match="outra medida: chave.versoes.scikit-image"):
        gravar_mapas_e1(raiz, Reduzida())
