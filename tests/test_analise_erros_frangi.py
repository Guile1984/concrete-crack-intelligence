"""Testes dos comandos frangi e selecionar da análise de erros (passo 12c).

Sem torch: rodam na job core. O Frangi usa os mapas e o gabarito sintéticos
do ``test_ajuste_frangi_comando`` (barra de 3 × 40 px nas fotos "a" e "b";
"c" sem fissura) e uma grade de três linhas gravada numa raiz temporária: a
melhor sem limpeza é a da posição 2, e o clDice dela na grade é o que a
própria medida dá, para a conferência de reprodução ter o que conferir. A
seleção usa tabelas de brinquedo de 3 seeds com 7 fotos. Um teste lê a
grade real da A66 e trava a posição 141, a do 0,7958 da A79.
"""

import json
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import caminho_grade_frangi
from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.analise_erros import (
    MAIOR_PERDA_FRANGI,
    MELHORES_CLDICE,
    PIORES_CLDICE,
    LinhaFoto,
    configuracao_sem_limpeza,
    linha_da_foto,
)
from concrete_crack.domain.grade import ConfiguracaoFrangi
from concrete_crack.presentation.analise_erros import (
    TabelaFrangi,
    TabelaSeed,
    caminho_selecao,
    caminho_tabela_frangi,
    caminho_tabela_rede,
    grade_do_frangi,
    gravar_tabela_frangi,
    gravar_tabela_rede,
    ler_selecao,
    ler_tabela_frangi,
    main,
    media_cldice,
    selecao_s1,
    tabela_do_frangi,
)
from concrete_crack.services.ajuste_frangi import avaliar_grade
from test_ajuste_frangi_comando import MapasFalsos, gabarito

FOTOS = ["a", "b", "c"]
ESCOLHIDA = ConfiguracaoFrangi((1.0,), 0.0, 0.25, 0)


def media_da_escolhida() -> float:
    _, imagens = avaliar_grade(
        FOTOS,
        gabarito,
        MapasFalsos(),
        [ESCOLHIDA],
        REGRAS.conectividade_componentes,
        "zhang",
    ).por_configuracao[0]
    return media_cldice([linha_da_foto(i) for i in imagens])


def gravar_grade(raiz: Path, valor_escolhida: float) -> None:
    linhas = [
        (ConfiguracaoFrangi((1.0,), 0.0, 0.25, 100), 0.99),
        (ConfiguracaoFrangi((1.0,), 0.0, 0.15, 0), 0.10),
        (ESCOLHIDA, valor_escolhida),
    ]
    caminho = caminho_grade_frangi(raiz)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    texto = "\n".join(
        json.dumps(
            {
                "configuracao": {
                    "faixa": list(c.faixa),
                    "sigma_fundo": c.sigma_fundo,
                    "limiar": c.limiar,
                    "tamanho_minimo": c.tamanho_minimo,
                },
                "resumo": {"cldice": {"valor": v}},
            }
        )
        for c, v in linhas
    )
    caminho.write_text(texto + "\n", encoding="utf-8")


def test_frangi_por_foto_reproduz_a_grade(tmp_path: Path) -> None:
    valor = media_da_escolhida()
    gravar_grade(tmp_path, valor)
    tabela = tabela_do_frangi(
        tmp_path, FOTOS, gabarito, MapasFalsos(), referencia=valor
    )
    assert tabela.indice == 2 and tabela.configuracao == ESCOLHIDA
    assert [linha.foto for linha in tabela.linhas] == FOTOS
    assert tabela.linhas[2].cldice is None
    assert media_cldice(tabela.linhas) == pytest.approx(valor, abs=1e-12)


def test_grade_que_nao_da_a_referencia_e_recusada(tmp_path: Path) -> None:
    gravar_grade(tmp_path, media_da_escolhida())
    with pytest.raises(ValueError, match="referência da A79"):
        tabela_do_frangi(tmp_path, FOTOS, gabarito, MapasFalsos(), referencia=0.5)


def test_media_que_nao_reproduz_a_grade_e_recusada(tmp_path: Path) -> None:
    valor = media_da_escolhida() - 0.01
    gravar_grade(tmp_path, valor)
    with pytest.raises(ValueError, match="não reproduz a grade"):
        tabela_do_frangi(tmp_path, FOTOS, gabarito, MapasFalsos(), referencia=valor)


def test_ida_e_volta_da_tabela_do_frangi(tmp_path: Path) -> None:
    valor = media_da_escolhida()
    gravar_grade(tmp_path, valor)
    tabela = tabela_do_frangi(
        tmp_path, FOTOS, gabarito, MapasFalsos(), referencia=valor
    )
    destino = caminho_tabela_frangi(tmp_path)
    gravar_tabela_frangi(tabela, destino)
    assert ler_tabela_frangi(destino) == tabela


def lf(foto: str, cldice: float) -> LinhaFoto:
    return LinhaFoto(foto, 0.9, 0.9, 0.9, cldice)


NOMES = ["a", "b", "c", "d", "e", "f", "g"]


def seed(i: str, cldice_final: float, valores: list[float]) -> TabelaSeed:
    linhas = tuple(lf(f, v) for f, v in zip(NOMES, valores, strict=True))
    return TabelaSeed(i, 25, 0.55, 0.85, cldice_final, linhas, linhas)


TABELAS = [
    seed("s1_seed1", 0.80, [0.5] * 7),
    seed("s1_seed2", 0.90, [0.9, 0.2, 0.8, 0.7, 0.6, 0.95, 0.3]),
    seed("s1_seed3", 0.95, [0.9] * 7),
]
FRANGI = TabelaFrangi(
    141,
    ConfiguracaoFrangi((2.0, 4.0), 0.0, 0.75, 0),
    0.79,
    tuple(lf(f, 0.8) for f in NOMES),
)


def test_selecao_usa_a_seed_mediana() -> None:
    selecao = selecao_s1(TABELAS, FRANGI)
    assert (selecao.experiment_id, selecao.epoca, selecao.limiar) == (
        "s1_seed2",
        25,
        0.55,
    )
    grupos = {f.foto: f.grupos for f in selecao.fotos}
    assert PIORES_CLDICE in grupos["b"] and MAIOR_PERDA_FRANGI in grupos["b"]
    assert MELHORES_CLDICE in grupos["f"]
    assert len(selecao.fotos) == 7


def test_main_selecionar_grava_e_lista(tmp_path: Path, capsys) -> None:
    gravar_tabela_rede(TABELAS, caminho_tabela_rede(tmp_path))
    gravar_tabela_frangi(FRANGI, caminho_tabela_frangi(tmp_path))
    assert main(["--raiz", str(tmp_path), "selecionar"]) == 0
    saida = capsys.readouterr().out
    assert "Seed mediana: s1_seed2 (e25), limiar 0.55; grupos de 5" in saida
    assert "7 fotos." in saida
    assert ler_selecao(caminho_selecao(tmp_path)) == selecao_s1(TABELAS, FRANGI)


def test_main_selecionar_sem_as_tabelas_devolve_2(tmp_path: Path, capsys) -> None:
    assert main(["--raiz", str(tmp_path), "selecionar"]) == 2
    assert "Erro" in capsys.readouterr().err


def test_grade_real_da_a66_da_a_referencia_da_a79() -> None:
    raiz_real = Path(__file__).resolve().parents[1]
    indice, configuracao, valor = configuracao_sem_limpeza(
        grade_do_frangi(caminho_grade_frangi(raiz_real))
    )
    assert indice == 141
    assert configuracao == ConfiguracaoFrangi((2.0, 4.0, 8.0, 16.0), 0.0, 0.75, 0)
    assert valor == REGRAS.cldice_frangi_sem_limpeza
