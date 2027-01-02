"""Testes da configuração final: o par único e o congelamento (17a; A101, A111).

Sem torch: rodam na job core. Os do comando usam as fotos do ``test_erro_borda``,
com uma fissura vertical de 5 px, e uma rede que também marca uma manchinha de
60 px, um risco fraco, a 0,3, e uma folga de 2 px de cada lado, a 0,4. A resposta
certa é conhecida antes: o limiar 0,35, o primeiro acima do risco, e a limpeza de
100 px. A folga não muda o clDice, mas o Dice preferiria um limiar maior.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import test_treino_ler_s1 as s1
from concrete_crack.config.caminhos import (
    caminho_configuracao_final,
    caminho_manifesto_mapas_s1,
    pasta_mapas_rede,
)
from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.configuracao_final import (
    Combinacao,
    ConfiguracaoFinal,
    EscolhaDoPar,
    RedeCongelada,
    avaliar_combinacoes,
    escolher_par,
    montar_combinacoes,
)
from concrete_crack.infrastructure.configuracao_final_json import (
    gravar_configuracao_final,
    ler_configuracao_final,
)
from concrete_crack.presentation import configuracao_final as cf
from concrete_crack.presentation import mapas_rede, treino
from test_erro_borda import LADO, grandes
from test_treino_escolher import AMBIENTE_ESCOLHA

GRADE = montar_combinacoes((0.5, 0.9), (0, 100))
REDE = RedeCongelada("a", 1, 25, "f" * 64)
CONFIGURACAO = ConfiguracaoFinal(
    1, 0.85, 100, 8, 0.5, "float32", "a" * 64, "b" * 64, (REDE,)
)


def test_a_grade_real_tem_36_pares_com_o_limiar_por_fora() -> None:
    pares = cf.combinacoes_da_rede()
    assert len(pares) == len(set(pares)) == 36
    assert pares[:4] == (
        Combinacao(0.05, 0),
        Combinacao(0.05, 100),
        Combinacao(0.05, 1000),
        Combinacao(REGRAS.limiares_rede[1], 0),
    )
    assert pares[-1] == Combinacao(0.99, 1000)


@pytest.mark.parametrize(
    ("limiares", "tamanhos"), [((), (0,)), ((0.5,), ()), ((0.9, 0.5), (0,))]
)
def test_grade_vazia_ou_fora_de_ordem_e_recusada(
    limiares: tuple, tamanhos: tuple
) -> None:
    with pytest.raises(ValueError, match="ordem crescente"):
        montar_combinacoes(limiares, tamanhos)


def test_vence_a_maior_media_e_nao_a_melhor_de_uma_seed() -> None:
    """A 2ª ganha em uma seed por muito; a 3ª é boa nas três."""
    notas = [[0.1, 0.9, 0.8, 0.0], [0.1, 0.5, 0.8, 0.0], [0.1, 0.5, 0.8, 0.0]]
    escolha = escolher_par(notas, GRADE)
    assert (escolha.indice, escolha.combinacao) == (2, Combinacao(0.9, 0))
    assert escolha.cldice_medio == pytest.approx(0.8)


def test_empate_exato_fica_com_a_primeira() -> None:
    escolha = escolher_par([[0.5, 0.7, 0.7, 0.7]], GRADE)
    assert escolha.combinacao == Combinacao(0.5, 100)


@pytest.mark.parametrize("notas", [[], [[0.1, 0.2]], [[0.1, 0.2, 0.3, float("nan")]]])
def test_notas_que_nao_servem_sao_recusadas(notas: list) -> None:
    with pytest.raises(ValueError):
        escolher_par(notas, GRADE)


def test_a_limpeza_vem_depois_do_limiar() -> None:
    """Uma mancha de 200 px em 0,5 tem só 50 em 0,9: a limpeza só a tira ali."""
    mapa = np.zeros((40, 300), dtype=np.float32)
    mapa[30:32, 0:300] = 1.0  # a fissura, com 600 px
    mapa[5:15, 10:30] = 0.6
    mapa[5:10, 10:20] = 0.95
    gabarito = np.zeros((40, 300), dtype=bool)
    gabarito[30:32] = True
    medidas = avaliar_combinacoes("f", mapa, gabarito, GRADE, "zhang", 8)
    assert [a.pixels.fp for a in medidas] == [200, 200, 50, 0]
    assert all(a.pixels.vp == 600 for a in medidas)
    assert medidas[3].esqueletos.d_p < medidas[2].esqueletos.d_p


class Rede(s1.Fabrica):
    def __init__(self, fim: str = "aa") -> None:
        self.fim = fim

    def sha256(self, epoca: int) -> str:
        return f"{epoca:02d}" * 31 + self.fim  # um por seed, como nos pesos reais

    def segmentador(self, candidato):
        if candidato.epoca == 28:  # a vencedora não pode ser a primeira época
            return s1.Segmentador(0.0, 0.0)
        return self

    def mapear(self, imagem: np.ndarray) -> np.ndarray:
        mapa = np.zeros(imagem.shape[:2], dtype=np.float32)
        mapa[:, 546:555] = 0.4
        mapa[:, 548:553] = 0.97
        mapa[20:30, 20:26] = 0.97  # 60 px: a limpeza de 100 apaga
        mapa[:, 100:110] = 0.3
        return mapa


@pytest.fixture(scope="module")
def raiz_do_s1(tmp_path_factory) -> Path:
    pasta = tmp_path_factory.mktemp("final")
    redes = [Rede("aa"), Rede("bb"), Rede("cc")]
    with pytest.MonkeyPatch.context() as troca:
        troca.setattr(s1, "fotos", grandes)
        raiz = s1.raiz_com_s1(pasta, redes)
    conjuntos = [
        mapas_rede.gravar_mapas(
            raiz, cf.vencedor_do_registro(registro), grandes(), AMBIENTE_ESCOLHA, rede
        )
        for registro, rede in zip(treino.ler_s1(raiz)[0], redes, strict=True)
    ]
    mapas_rede.gravar_manifesto(
        caminho_manifesto_mapas_s1(raiz), conjuntos, AMBIENTE_ESCOLHA
    )
    return raiz


@pytest.fixture
def raiz(raiz_do_s1: Path, tmp_path: Path, monkeypatch) -> Path:
    copia = tmp_path / "projeto"
    shutil.copytree(raiz_do_s1, copia)
    monkeypatch.setattr(cf, "fotos_da_escolha", lambda _: grandes())
    monkeypatch.setattr(cf, "ambiente_da_escolha", lambda _: AMBIENTE_ESCOLHA)
    return copia


def test_main_escolhe_o_par_certo_e_congela(raiz: Path, capsys) -> None:
    assert cf.main(["--raiz", str(raiz)]) == 0
    saida = capsys.readouterr().out
    assert "Vencedora: limiar 0.35, limpeza de 100 px" in saida
    assert "clDice médio 1.0000; Dice médio 0.7143" in saida  # 2 × 5 ÷ (5 + 9)
    dados = json.loads(cf.caminho_selecao(raiz).read_text(encoding="utf-8"))
    assert dados["vencedora"]["cldice_medio"] == 1.0
    assert not dados["vencedora"]["limiar_na_ponta"]
    sem_limpeza = dados["vencedora"]["indice"] - 1
    for seed in dados["seeds"].values():
        assert len(seed["cldice"]) == len(seed["dice"]) == 36
        assert seed["cldice"][sem_limpeza] < 1
        assert seed["complementares"]["f1_tolerante"] == 1.0
        for foto in seed["fotos"].values():
            assert foto["pixels"] == [5 * LADO, 4 * LADO, 0, LADO**2 - 9 * LADO]
    final = ler_configuracao_final(caminho_configuracao_final(raiz))
    assert (final.escala, final.limiar, final.tamanho_minimo) == (1, 0.35, 100)
    assert final.conectividade == 8 and final.precisao == "float32"
    assert [(r.experiment_id, r.seed) for r in final.redes] == [
        (f"s1_seed{seed}", seed) for seed in REGRAS.seeds_treino
    ]
    registro = treino.ler_s1(raiz)[0][0]
    vencedor = cf.vencedor_do_registro(registro)
    assert final.redes[0].epoca == vencedor.candidato.epoca != min(vencedor.shas)
    assert final.redes[0].sha256 == vencedor.shas[vencedor.candidato.epoca]


def test_rodar_de_novo_usa_o_guardado_e_da_o_mesmo(
    raiz: Path, capsys, monkeypatch
) -> None:
    assert cf.main(["--raiz", str(raiz)]) == 0
    antes = [
        p.read_bytes()
        for p in (cf.caminho_selecao(raiz), caminho_configuracao_final(raiz))
    ]
    capsys.readouterr()

    def proibido(*_):
        raise AssertionError("mediu de novo")

    monkeypatch.setattr(cf, "avaliar_combinacoes", proibido)
    assert cf.main(["--raiz", str(raiz)]) == 0
    assert capsys.readouterr().err.count("(pronta)") == 6
    assert antes == [
        p.read_bytes()
        for p in (cf.caminho_selecao(raiz), caminho_configuracao_final(raiz))
    ]


def test_interrompido_guarda_as_fotos_prontas(raiz: Path, capsys, monkeypatch) -> None:
    real, feitas = cf.avaliar_combinacoes, []

    def para_na_quarta(*args):
        if len(feitas) == 3:
            raise KeyboardInterrupt
        feitas.append(args[0])
        return real(*args)

    monkeypatch.setattr(cf, "avaliar_combinacoes", para_na_quarta)
    assert cf.main(["--raiz", str(raiz)]) == 130
    assert not cf.caminho_selecao(raiz).exists()
    assert not caminho_configuracao_final(raiz).exists()
    monkeypatch.setattr(cf, "avaliar_combinacoes", real)
    capsys.readouterr()
    assert cf.main(["--raiz", str(raiz)]) == 0
    assert capsys.readouterr().err.count("(pronta)") == 3


def test_progresso_de_outro_codigo_e_recusado(raiz: Path, capsys, monkeypatch) -> None:
    assert cf.main(["--raiz", str(raiz)]) == 0
    outro = dataclasses.replace(AMBIENTE_ESCOLHA, arvore_src="b" * 40)
    monkeypatch.setattr(cf, "ambiente_da_escolha", lambda _: outro)
    assert cf.main(["--raiz", str(raiz)]) == 2
    assert "arvore_src" in capsys.readouterr().err


def test_mapas_que_nao_refazem_o_registro_param_tudo(raiz: Path, capsys) -> None:
    caminho = treino.caminho_registro_execucao(raiz, "s1_seed20261206")
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    for finalista in dados["resultado"]["finalistas"]:
        finalista["cldice"] *= 0.999
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    assert cf.main(["--raiz", str(raiz)]) == 2
    assert "o registro diz" in capsys.readouterr().err
    assert not caminho_configuracao_final(raiz).exists()


def test_mapa_trocado_e_recusado(raiz: Path, capsys) -> None:
    alvo = sorted(pasta_mapas_rede(raiz).rglob("*.npy"))[0]
    dados = bytearray(alvo.read_bytes())
    dados[-1] ^= 1
    alvo.write_bytes(bytes(dados))
    assert cf.main(["--raiz", str(raiz)]) == 2
    assert "não é o do manifesto" in capsys.readouterr().err


def test_configuracao_congelada_nao_e_trocada(raiz: Path, capsys) -> None:
    gravar_configuracao_final(CONFIGURACAO, caminho_configuracao_final(raiz))
    antes = caminho_configuracao_final(raiz).read_bytes()
    assert cf.main(["--raiz", str(raiz)]) == 2
    assert "já está congelada" in capsys.readouterr().err
    assert caminho_configuracao_final(raiz).read_bytes() == antes
    assert not cf.caminho_selecao(raiz).exists()


def test_ponta_da_grade_e_avisada(raiz: Path) -> None:
    registro = treino.ler_s1(raiz)[0][0]
    medida = cf.medir_seed(raiz, registro, grandes(), AMBIENTE_ESCOLHA)
    pares = cf.combinacoes_da_rede()
    for indice, na_ponta in ((32, False), (33, True)):
        escolha = EscolhaDoPar(indice, pares[indice], 0.9)
        extras = cf.contagens_no_vencedor(raiz, medida, pares[indice], grandes())
        dados = cf.montar_relatorio([medida], escolha, [extras])
        assert dados["vencedora"]["limiar_na_ponta"] is na_ponta
        assert ("ponta da grade" in cf.formatar(dados)) is na_ponta


def test_o_guardado_diz_em_que_grade_foi_medido(raiz: Path) -> None:
    registro = treino.ler_s1(raiz)[0][0]
    cf.medir_seed(raiz, registro, grandes(), AMBIENTE_ESCOLHA)
    pasta = treino.pasta_local_do_treino(raiz, registro.plano.experiment_id)
    arquivos = sorted((pasta / "cache_final").rglob("*.json"))
    assert len(arquivos) == 2
    chave = json.loads(arquivos[0].read_text(encoding="utf-8"))["chave"]
    pares = cf.combinacoes_da_rede()
    assert chave["limiares"] == [[c.limiar, c.tamanho_minimo] for c in pares]


def test_json_da_configuracao_vai_e_volta_e_so_grava_uma_vez(tmp_path: Path) -> None:
    caminho = tmp_path / "manifests" / "c.json"
    gravar_configuracao_final(CONFIGURACAO, caminho)
    assert ler_configuracao_final(caminho) == CONFIGURACAO
    gravar_configuracao_final(CONFIGURACAO, caminho)
    for troca in ({"limiar": 0.9}, {"tamanho_minimo": 0}):
        outra = dataclasses.replace(CONFIGURACAO, **troca)
        with pytest.raises(ValueError, match="já está congelada"):
            gravar_configuracao_final(outra, caminho)
    assert ler_configuracao_final(caminho) == CONFIGURACAO
    caminho.write_text('{"formato": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="formato 1"):
        ler_configuracao_final(caminho)


@pytest.mark.parametrize(
    "troca",
    [
        {"escala": 0},
        {"limiar": 1.0},
        {"tamanho_minimo": -1},
        {"redes": ()},
        {"redes": (REDE, dataclasses.replace(REDE, experiment_id="b", seed=2))},
    ],
)
def test_configuracao_impossivel_e_recusada(troca: dict) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(CONFIGURACAO, **troca)
