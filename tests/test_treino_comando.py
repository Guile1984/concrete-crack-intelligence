"""Testes do comando do treino: planejar e as conferências do rodar (A79, 9l).

Sem torch e sem imagens: rodam na job core. Cada teste monta uma raiz
temporária com cópias dos manifestos reais que o comando lê. A montagem da
rede, que exige torch, é testada em ``test_sessao_torch.py``; a sessão
inteira, com GPU e os dados reais, só roda no Colab.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from concrete_crack.config.caminhos import (
    caminho_fontes,
    caminho_manifesto_arquivos,
    caminho_manifesto_pesos_unet,
    caminho_manifesto_pixels,
    caminho_split,
    pasta_dados_brutos,
    pasta_modelos,
    pasta_tiles,
)
from concrete_crack.config.regras import REGRAS
from concrete_crack.domain import registro_execucao as rx
from concrete_crack.domain.cabecalho_execucao import Ambiente, Plano
from concrete_crack.domain.identidade_execucao import hash_das_regras
from concrete_crack.infrastructure.arquivos import sha256_do_arquivo
from concrete_crack.infrastructure.manifesto_pixels_json import (
    carregar_manifesto_pixels,
)
from concrete_crack.infrastructure.registro_divisao_json import (
    carregar_registro_divisao,
)
from concrete_crack.infrastructure.registro_execucao_json import (
    gravar_registro,
    ler_registro,
)
from concrete_crack.presentation.tiles import ResultadoTiles
from concrete_crack.presentation.treino import (
    caminho_registro_execucao,
    conferir_contagens,
    conferir_gpu_da_retomada,
    conferir_regras,
    conferir_tiles,
    configuracao_do_treino,
    fotos_da_validacao,
    gpu_pelo_nome,
    gravar_plano,
    main,
    montar_plano,
    pasta_do_treino,
    pesos_do_encoder,
    registro_da_sessao,
)
from concrete_crack.services.treino import conferir_configuracao

RAIZ_REAL = Path(__file__).resolve().parents[1]
ID = "s1_unet_base_seed20261205"
AMBIENTE = Ambiente(
    commit="a" * 40,
    alteracoes_nao_commitadas=False,
    precisao="bfloat16",
    modo_deterministico=True,
    gpu="L4",
    unidades_antes=199.4,
    versoes={"python": "3.12"},
    runtime_colab="teste",
    inicio="2026-12-13T18:00:00-03:00",
)


def montar_raiz(tmp_path: Path) -> Path:
    raiz = tmp_path / "projeto"
    for caminho in (
        caminho_fontes,
        lambda r: caminho_manifesto_arquivos(r, "ccsd"),
        caminho_split,
        caminho_manifesto_pixels,
        caminho_manifesto_pesos_unet,
    ):
        destino = caminho(raiz)
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(caminho(RAIZ_REAL), destino)
    return raiz


def planejar_sem_referencia(raiz: Path, *argumentos):
    """Grava um plano como os do S1, que não tinham um treino de referência.

    As conferências contra a referência (A105) estão em ``test_uma_variavel``.
    """
    return gravar_plano(raiz, montar_plano(raiz, *argumentos))


def planejar_padrao(raiz: Path, seed: int = REGRAS.seeds_treino[0]):
    return planejar_sem_referencia(
        raiz,
        ID,
        seed,
        "A U-Net supera o Frangi na validação.",
        "nenhuma (execução base)",
        "frangi_ajuste_v1",
    )


# planejar


def test_grava_o_plano_com_as_regras_e_os_manifestos(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    lido = ler_registro(caminho_registro_execucao(raiz, ID))
    plano = lido.plano
    assert lido.andamento.status == rx.PLANEJADO
    assert lido.ambiente is None and not lido.andamento.epocas
    assert (plano.experiment_id, plano.seed, plano.fonte_id) == (
        ID,
        20261205,
        "ccsd",
    )
    assert plano.versao_dataset == "v1"
    assert plano.sha256_manifesto == sha256_do_arquivo(
        caminho_manifesto_arquivos(raiz, "ccsd")
    )
    assert plano.sha256_split == sha256_do_arquivo(caminho_split(raiz))


def test_hash_do_plano_e_o_da_identidade_do_last(tmp_path: Path) -> None:
    """Com tuplas (como o last calcula) ou com listas (como o JSON guarda)."""
    raiz = montar_raiz(tmp_path)
    plano = planejar_padrao(raiz).plano
    assert plano.hash_regras == hash_das_regras(dataclasses.asdict(REGRAS))
    assert set(plano.regras) == {campo.name for campo in dataclasses.fields(REGRAS)}


def test_seed_fora_das_pre_registradas_e_recusada(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    with pytest.raises(ValueError, match="seeds_treino"):
        planejar_padrao(raiz, seed=12345)
    assert not caminho_registro_execucao(raiz, ID).exists()


def test_registro_existente_nao_e_sobrescrito(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    destino = caminho_registro_execucao(raiz, ID)
    antes = destino.read_bytes()
    with pytest.raises(FileExistsError, match="não se reescreve"):
        planejar_padrao(raiz, seed=REGRAS.seeds_treino[1])
    assert destino.read_bytes() == antes


def test_split_de_outro_manifesto_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    with caminho_manifesto_arquivos(raiz, "ccsd").open("ab") as saida:
        saida.write(b"\n")
    with pytest.raises(ValueError, match="manifesto de arquivos atual"):
        planejar_padrao(raiz)


def test_identificador_invalido_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    with pytest.raises(ValueError, match="experiment_id"):
        montar_plano(raiz, "S1 com espaço", REGRAS.seeds_treino[0], "h", "v", "r")


def test_main_grava_e_depois_recusa_repetir(tmp_path: Path, capsys) -> None:
    raiz = montar_raiz(tmp_path)
    referencia = caminho_registro_execucao(raiz, "s1_seed20261205")
    referencia.parent.mkdir()
    shutil.copyfile(RAIZ_REAL / "experiments" / referencia.name, referencia)
    argv = [
        "--raiz",
        str(raiz),
        "planejar",
        ID,
        "--seed",
        "20261206",
        "--hipotese",
        "h",
        "--variavel",
        "nenhuma",
        "--referencia",
        "s1_seed20261205",
    ]
    assert main(argv) == 0
    assert "commit e o push" in capsys.readouterr().out
    assert ler_registro(caminho_registro_execucao(raiz, ID)).plano.seed == 20261206
    assert main(argv) == 2
    assert "já existe" in capsys.readouterr().err


# rodar: regras e registro da sessão


def test_regras_diferentes_das_do_plano_sao_recusadas(tmp_path: Path) -> None:
    plano = planejar_padrao(montar_raiz(tmp_path)).plano
    conferir_regras(plano)
    regras = dict(plano.regras, n_epocas=31)
    outro = dataclasses.replace(
        plano, regras=regras, hash_regras=hash_das_regras(regras)
    )
    with pytest.raises(ValueError, match="não são as do plano"):
        conferir_regras(outro)


def em_execucao_no_drive(registro, pasta: Path) -> Path:
    andamento = rx.mudar_status(registro.andamento, rx.EM_EXECUCAO, REGRAS.n_epocas)
    copia = dataclasses.replace(registro, andamento=andamento, ambiente=AMBIENTE)
    pasta.mkdir(parents=True, exist_ok=True)
    destino = pasta / f"{ID}.json"
    gravar_registro(copia, destino)
    return destino


def test_sem_copia_no_drive_vale_o_plano_do_commit(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    planejar_padrao(raiz)
    pasta = pasta_do_treino(tmp_path / "drive", ID)
    assert registro_da_sessao(raiz, ID, pasta).andamento.status == rx.PLANEJADO


def test_copia_do_drive_com_o_mesmo_plano_e_a_usada(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    registro = planejar_padrao(raiz)
    pasta = pasta_do_treino(tmp_path / "drive", ID)
    em_execucao_no_drive(registro, pasta)
    usado = registro_da_sessao(raiz, ID, pasta)
    assert usado.andamento.status == rx.EM_EXECUCAO
    assert usado.ambiente == AMBIENTE


def test_copia_do_drive_de_outro_plano_e_recusada(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    registro = planejar_padrao(raiz)
    pasta = pasta_do_treino(tmp_path / "drive", ID)
    plano = dataclasses.replace(registro.plano, hipotese="Outra hipótese.")
    em_execucao_no_drive(dataclasses.replace(registro, plano=plano), pasta)
    with pytest.raises(ValueError, match="outro plano"):
        registro_da_sessao(raiz, ID, pasta)


def test_registro_do_commit_fora_de_planejado_e_recusado(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    registro = planejar_padrao(raiz)
    destino = caminho_registro_execucao(raiz, ID)
    destino.unlink()
    em_execucao_no_drive(registro, destino.parent)
    with pytest.raises(ValueError, match="só um registro planejado"):
        registro_da_sessao(raiz, ID, pasta_do_treino(tmp_path / "drive", ID))


# rodar: GPU


@pytest.mark.parametrize(("nome", "gpu"), [("NVIDIA L4", "L4"), ("Tesla T4", "T4")])
def test_gpus_pre_registradas_pelo_nome_exato(nome: str, gpu: str) -> None:
    assert gpu_pelo_nome(nome) == gpu
    assert dict(REGRAS.precisao_por_gpu)[gpu] in {"bfloat16", "float16"}


@pytest.mark.parametrize("nome", ["NVIDIA L40S", "NVIDIA A100-SXM4-40GB", "L4"])
def test_outras_gpus_sao_recusadas(nome: str) -> None:
    with pytest.raises(ValueError, match="R21"):
        gpu_pelo_nome(nome)


def test_retomada_em_outra_gpu_e_recusada(tmp_path: Path) -> None:
    registro = planejar_padrao(montar_raiz(tmp_path))
    conferir_gpu_da_retomada(registro, "T4")
    comecado = dataclasses.replace(registro, ambiente=AMBIENTE)
    conferir_gpu_da_retomada(comecado, "L4")
    with pytest.raises(ValueError, match="sem GPU mista"):
        conferir_gpu_da_retomada(comecado, "T4")


# rodar: tiles e contagens


class GeracaoFalsa:
    def __init__(self, modo: str = "conferido") -> None:
        self.modo = modo
        self.chamadas = 0

    def __call__(self, raiz, fonte_id, progresso) -> ResultadoTiles:
        self.chamadas += 1
        return ResultadoTiles(self.modo, 458, 43_448, 0)


def test_recibo_evita_regerar_na_mesma_maquina(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    gerar = GeracaoFalsa()
    assert conferir_tiles(raiz, "a" * 40, gerar) is True
    assert conferir_tiles(raiz, "a" * 40, gerar) is False
    assert gerar.chamadas == 1
    recibo = json.loads(
        (pasta_tiles(raiz, "ccsd") / "conferencia.json").read_text(encoding="utf-8")
    )
    assert recibo["sha256_manifesto_pixels"] == sha256_do_arquivo(
        caminho_manifesto_pixels(raiz)
    )
    assert conferir_tiles(raiz, "b" * 40, gerar) is True
    assert gerar.chamadas == 2


def test_geracao_que_nao_confere_e_recusada_sem_recibo(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    with pytest.raises(ValueError, match="modo conferido"):
        conferir_tiles(raiz, "a" * 40, GeracaoFalsa("registrado"))
    assert not (pasta_tiles(raiz, "ccsd") / "conferencia.json").exists()


def test_contagens_medidas_passam() -> None:
    conferir_contagens(4_223, 10_955, 1_056, 69)


@pytest.mark.parametrize(
    ("contagens", "mensagem"),
    [
        ((4_222, 10_956, 1_056, 69), "com fissura: 4222 em vez de 4223"),
        ((4_223, 10_954, 1_056, 69), "tiles do treino: 15177 em vez de 15178"),
        ((4_223, 10_955, 1_055, 69), "lotes por época: 1055 em vez de 1056"),
        ((4_223, 10_955, 1_056, 68), "fotos de validação: 68 em vez de 69"),
    ],
)
def test_contagem_diferente_e_recusada(contagens, mensagem: str) -> None:
    with pytest.raises(ValueError, match=mensagem):
        conferir_contagens(*contagens)


def test_configuracao_e_a_das_regras_do_plano(tmp_path: Path) -> None:
    plano: Plano = planejar_padrao(montar_raiz(tmp_path)).plano
    com = [f"a/{x}_0" for x in range(0, 4 * 4223, 4)]
    vazios = [f"b/{x}_0" for x in range(0, 4 * 10955, 4)]
    config = configuracao_do_treino(com, vazios, plano.seed, "L4")
    conferir_configuracao(config, plano)
    assert config.passos_por_epoca == 1056
    assert config.gpu == "L4"


# rodar: validação e pesos


def test_fotos_da_validacao_seguem_o_split_e_o_manifesto(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    itens = fotos_da_validacao(raiz)
    validacao = carregar_registro_divisao(caminho_split(raiz)).divisao.validacao
    manifesto = carregar_manifesto_pixels(caminho_manifesto_pixels(raiz))
    brutos = pasta_dados_brutos(raiz, "ccsd")
    assert len(itens) == 69
    assert [item.foto for item in itens] == [brutos / foto for foto in validacao]
    primeiro = manifesto.da_foto(validacao[0]).escalas[0]
    assert primeiro.fator == 1
    assert (itens[0].sha256_foto, itens[0].sha256_mascara) == (
        primeiro.foto,
        primeiro.mascara,
    )
    assert all(item.mascara.parent.name == "BW" for item in itens)


def test_pesos_baixados_so_se_faltarem(tmp_path: Path) -> None:
    raiz = montar_raiz(tmp_path)
    baixados = []

    def baixar(url: str, destino: Path) -> Path:
        baixados.append(url)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(b"pesos")
        return destino

    caminho, sha = pesos_do_encoder(raiz, baixar)
    assert caminho == pasta_modelos(raiz) / "resnet18-f37072fd.pth"
    assert sha.startswith("f37072fd")
    assert baixados == ["https://download.pytorch.org/models/resnet18-f37072fd.pth"]
    pesos_do_encoder(raiz, baixar)
    assert len(baixados) == 1
