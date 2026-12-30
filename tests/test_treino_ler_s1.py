"""Testes do subcomando ler-s1 (passo 11d; A79, regras 1 a 5).

Sem torch: rodam na job core. Cada seed do S1 é planejada numa raiz
temporária com o seu ``experiment_id`` (``s1_seed<seed>``), ganha uma cópia
"em execução" com as 30 épocas de Dice crescente do ``test_treino_escolher``
e passa pelo ``escolher`` com uma fábrica de brinquedo. A fábrica "boa" dá
clDice final 1; a "ruim" prevê a fissura a 0,5 e um risco fora dela a 0,9, e
o melhor clDice é 2/3 (limiares até 0,45), com os 3 candidatos empatados no
clDice e no Dice refeito: vence a época mais cedo, a 28 (A90). O Dice de
validação cresce 0,01 por época até 0,80: pico na época 30, entre as 3
últimas, e D(30) − D(20) = 0,10 ≥ 0,02, o que é treino curto pela regra 2 em
todas as seeds.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.identidade_execucao import hash_das_regras
from concrete_crack.infrastructure.cache_escolha_json import (
    FORMATO_S1,
    ITENS_DO_FORMATO_2,
)
from concrete_crack.infrastructure.registro_execucao_json import gravar_registro
from concrete_crack.presentation.treino import (
    caminho_registro_execucao,
    cldice_final,
    ids_do_s1,
    ler_s1,
    main,
)
from test_treino_comando import AMBIENTE, montar_raiz, planejar_sem_referencia
from test_treino_escolher import (
    Fabrica,
    Segmentador,
    escolher,
    fotos,
    linhas_coerentes,
)


class FabricaRuim(Fabrica):
    def segmentador(self, candidato) -> Segmentador:
        return Segmentador(0.5, 0.9)


def planejar_seed(raiz: Path, seed: int):
    return planejar_sem_referencia(
        raiz,
        f"s1_seed{seed}",
        seed,
        "A U-Net supera o Frangi em pé de igualdade.",
        "nenhuma; configuração de referência do S1",
        "frangi_grade_v1",
    )


def concluir(tmp_path: Path, raiz: Path, seed: int, fabrica) -> None:
    registro = planejar_seed(raiz, seed)
    andamento = rx.mudar_status(registro.andamento, rx.EM_EXECUCAO, REGRAS.n_epocas)
    andamento = dataclasses.replace(andamento, epocas=tuple(linhas_coerentes(30)))
    copia = dataclasses.replace(registro, andamento=andamento, ambiente=AMBIENTE)
    experiment_id = f"s1_seed{seed}"
    destino = tmp_path / "drive" / experiment_id / f"{experiment_id}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    gravar_registro(copia, destino)
    escolher(raiz, experiment_id, destino, 190.0, fabrica=fabrica, fotos=fotos())


def caches_no_formato_do_s1(raiz: Path) -> None:
    """Tira dos caches o que os do S1 não guardaram (formato 1; A95)."""
    for caminho in (raiz / "data" / "treinos").rglob("cache_escolha/*/*.json"):
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        dados["formato"] = FORMATO_S1
        for nome in ITENS_DO_FORMATO_2:
            del dados["chave"][nome]
        caminho.write_text(json.dumps(dados), encoding="utf-8")


def raiz_com_s1(tmp_path: Path, fabricas) -> Path:
    raiz = montar_raiz(tmp_path)
    for seed, fabrica in zip(REGRAS.seeds_treino, fabricas, strict=True):
        concluir(tmp_path, raiz, seed, fabrica)
    caches_no_formato_do_s1(raiz)
    return raiz


def test_ids_do_s1_seguem_as_seeds() -> None:
    assert ids_do_s1() == ["s1_seed20261205", "s1_seed20261206", "s1_seed20261207"]


def test_duas_boas_e_uma_ruim_superam_o_frangi_mas_instaveis(tmp_path: Path) -> None:
    raiz = raiz_com_s1(tmp_path, [Fabrica(), Fabrica(), FabricaRuim()])
    registros, leitura = ler_s1(raiz)
    assert [cldice_final(r) for r in registros] == pytest.approx([1.0, 1.0, 2 / 3])
    assert leitura.cldice_medio == pytest.approx((1 + 1 + 2 / 3) / 3)
    assert not leitura.nao_supera_frangi and leitura.rotulo_frangi is None
    assert leitura.amplitude_cldice == pytest.approx(1 / 3)
    assert leitura.instavel
    assert all(s.treino_curto and s.epoca_pico == 30 for s in leitura.seeds)


def test_tres_ruins_nao_superam_o_frangi_por_treino_curto(tmp_path: Path) -> None:
    raiz = raiz_com_s1(tmp_path, [FabricaRuim()] * 3)
    _, leitura = ler_s1(raiz)
    assert leitura.cldice_medio == pytest.approx(2 / 3)
    assert leitura.nao_supera_frangi
    assert leitura.rotulo_frangi == "treino curto"
    assert leitura.amplitude_cldice == 0 and not leitura.instavel


def test_seed_sem_escolha_final_e_recusada(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    for seed in REGRAS.seeds_treino[:2]:
        concluir(tmp_path, raiz, seed, Fabrica())
    planejar_seed(raiz, REGRAS.seeds_treino[2])
    with pytest.raises(ValueError, match="Ainda sem a escolha final: s1_seed20261207"):
        ler_s1(raiz)


def test_seed_sem_registro_e_recusada(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    concluir(tmp_path, raiz, REGRAS.seeds_treino[0], Fabrica())
    with pytest.raises(FileNotFoundError):
        ler_s1(raiz)


def test_registros_de_regras_diferentes_sao_recusados(tmp_path: Path) -> None:
    raiz = raiz_com_s1(tmp_path, [Fabrica()] * 3)
    caminho = caminho_registro_execucao(raiz, "s1_seed20261207")
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    dados["plano"]["regras"]["treinos_previstos"] = 11
    dados["plano"]["hash_regras"] = hash_das_regras(dados["plano"]["regras"])
    caminho.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="regras diferentes"):
        ler_s1(raiz)


def test_cldice_final_sem_resultado_e_recusado(tmp_path: Path) -> None:
    registro = planejar_seed(montar_raiz(tmp_path), REGRAS.seeds_treino[0])
    with pytest.raises(ValueError, match="não tem resultado"):
        cldice_final(registro)


def test_main_imprime_a_leitura(tmp_path: Path, capsys) -> None:
    raiz = raiz_com_s1(tmp_path, [Fabrica(), Fabrica(), FabricaRuim()])
    assert main(["--raiz", str(raiz), "ler-s1"]) == 0
    saida = capsys.readouterr().out
    assert (
        "s1_seed20261205: clDice final 1.0000 (época 29); pico do Dice na época 30 "
        "(0.8000); overfitting: não; treino curto: sim; platô alto: não; "
        "instabilidade numérica: não"
    ) in saida
    assert "s1_seed20261207: clDice final 0.6667 (época 28)" in saida
    assert (
        "clDice médio: 0.8889 (Frangi sem limpeza: 0.7958); supera o Frangi "
        "(regra 3): sim"
    ) in saida
    assert "Causa provável" not in saida
    assert (
        "Amplitude entre seeds: 0.3333 (máximo 0.0364); instável (regra 4): sim"
    ) in saida
