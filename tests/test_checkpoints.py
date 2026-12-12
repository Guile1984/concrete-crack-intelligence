"""Testes dos checkpoints do treino em CPU (A77; job dl, marcador torch).

O treino de teste é a U-Net da A68 em imagens de 64 px, com o AdamW das
regras. Cada passo sorteia os dados por um gerador próprio, que depende do
passo (como os geradores por coordenada da A76), muda a taxa conforme o
passo (como a programação da A74) e sorteia um ruído do gerador global do
torch, para provar que o estado dele também volta na retomada.
"""

from pathlib import Path

import pytest

from concrete_crack.config.regras import REGRAS
from concrete_crack.domain.candidatos import Candidato
from concrete_crack.domain.identidade_execucao import IdentidadeExecucao

pytestmark = pytest.mark.torch

IDENTIDADE = IdentidadeExecucao("a" * 40, "c" * 64)
PRECISAO = "float32"
SEED = REGRAS.seeds_treino[0]
PASSOS = 4
PASSOS_ANTES_DA_QUEDA = 2


def novo_treino(semente: int = 0):
    """Uma U-Net nova e o AdamW das regras."""
    import torch

    from concrete_crack.infrastructure.unet import UNetResNet18

    torch.manual_seed(semente)
    modelo = UNetResNet18(
        REGRAS.canais_decoder_unet,
        REGRAS.modo_subida_unet,
        REGRAS.media_normalizacao,
        REGRAS.desvio_normalizacao,
        REGRAS.estatisticas_bn_encoder,
    )
    otimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=REGRAS.taxa_aprendizado,
        betas=REGRAS.betas_adam,
        weight_decay=REGRAS.decaimento_pesos,
    )
    return modelo, otimizador


def passo_de_treino(modelo, otimizador, passo: int) -> None:
    import torch

    gerador = torch.Generator().manual_seed(1000 + passo)
    x = torch.rand(2, 3, 64, 64, generator=gerador)
    alvo = (torch.rand(2, 1, 64, 64, generator=gerador) > 0.9).float()
    x = x + 0.01 * torch.randn_like(x)
    for grupo in otimizador.param_groups:
        grupo["lr"] = REGRAS.taxa_aprendizado * (passo + 1) / PASSOS
    perda = torch.nn.functional.binary_cross_entropy_with_logits(modelo(x), alvo)
    otimizador.zero_grad()
    perda.backward()
    otimizador.step()


def guarda(pasta: Path):
    from concrete_crack.infrastructure.checkpoints import GuardaCheckpoints

    return GuardaCheckpoints(pasta, REGRAS.copias_last)


def ponto(epoca: int = 1, passo: int = PASSOS_ANTES_DA_QUEDA, candidatos=()):
    from concrete_crack.infrastructure.checkpoints import PontoRetomada

    return PontoRetomada(
        epoca=epoca, passo=passo, seed=SEED, candidatos=tuple(candidatos)
    )


def mesmos_tensores(a, b) -> bool:
    import torch

    estado_a, estado_b = a.state_dict(), b.state_dict()
    return set(estado_a) == set(estado_b) and all(
        torch.equal(estado_a[chave], estado_b[chave]) for chave in estado_a
    )


@pytest.fixture(scope="module")
def sem_queda():
    """O treino de referência: 4 passos seguidos, sem interrupção."""
    import torch

    modelo, otimizador = novo_treino()
    torch.manual_seed(99)
    for passo in range(PASSOS):
        passo_de_treino(modelo, otimizador, passo)
    return modelo


def treinar_e_cair(pasta: Path) -> None:
    """2 passos, grava o last e bagunça o gerador global, como uma sessão nova."""
    import torch

    modelo, otimizador = novo_treino()
    torch.manual_seed(99)
    for passo in range(PASSOS_ANTES_DA_QUEDA):
        passo_de_treino(modelo, otimizador, passo)
    guarda(pasta).gravar_last(modelo, otimizador, None, ponto(), IDENTIDADE, PRECISAO)
    torch.manual_seed(12345)


def test_retomada_continua_bit_a_bit(sem_queda, tmp_path: Path) -> None:
    treinar_e_cair(tmp_path)
    modelo, otimizador = novo_treino(semente=7)
    assert not mesmos_tensores(modelo, sem_queda)
    retomado = guarda(tmp_path).retomar(modelo, otimizador, None, IDENTIDADE, PRECISAO)
    assert retomado is not None
    for passo in range(retomado.passo, PASSOS):
        passo_de_treino(modelo, otimizador, passo)
    assert mesmos_tensores(modelo, sem_queda)


def test_controle_negativo_adamw_zerado_nao_reproduz(sem_queda, tmp_path: Path) -> None:
    import torch

    treinar_e_cair(tmp_path)
    modelo, otimizador = novo_treino(semente=7)
    retomado = guarda(tmp_path).retomar(modelo, otimizador, None, IDENTIDADE, PRECISAO)
    assert retomado is not None
    zerado = torch.optim.AdamW(
        modelo.parameters(),
        lr=REGRAS.taxa_aprendizado,
        betas=REGRAS.betas_adam,
        weight_decay=REGRAS.decaimento_pesos,
    )
    for passo in range(retomado.passo, PASSOS):
        passo_de_treino(modelo, zerado, passo)
    assert not mesmos_tensores(modelo, sem_queda)


def test_ponto_volta_com_epoca_passo_seed_e_top(tmp_path: Path) -> None:
    modelo, otimizador = novo_treino()
    top = (Candidato(4, 0.72, 0.45), Candidato(2, 0.70, 0.55))
    for candidato in top:
        guarda(tmp_path).gravar_candidato(modelo, candidato)
    guarda(tmp_path).gravar_last(
        modelo, otimizador, None, ponto(4, 1056 * 4, top), IDENTIDADE, PRECISAO
    )
    retomado = guarda(tmp_path).retomar(modelo, otimizador, None, IDENTIDADE, PRECISAO)
    assert retomado == ponto(4, 1056 * 4, top)


def test_sem_last_nao_ha_retomada(tmp_path: Path) -> None:
    modelo, otimizador = novo_treino()
    assert (
        guarda(tmp_path).retomar(modelo, otimizador, None, IDENTIDADE, PRECISAO) is None
    )


def test_last_usa_as_vagas_alternadas(tmp_path: Path) -> None:
    modelo, otimizador = novo_treino()
    caixa = guarda(tmp_path)
    usadas = [
        caixa.gravar_last(modelo, otimizador, None, ponto(e), IDENTIDADE, PRECISAO).name
        for e in (1, 2, 3)
    ]
    assert usadas == ["last_1.pt", "last_2.pt", "last_1.pt"]
    retomado = caixa.retomar(modelo, otimizador, None, IDENTIDADE, PRECISAO)
    assert retomado is not None
    assert retomado.epoca == 3


def test_identidade_divergente_recusa_sem_tocar_no_modelo(tmp_path: Path) -> None:
    import copy

    modelo, otimizador = novo_treino()
    guarda(tmp_path).gravar_last(
        modelo, otimizador, None, ponto(), IDENTIDADE, PRECISAO
    )
    outro, otimizador_outro = novo_treino(semente=7)
    antes = copy.deepcopy(outro)
    outra = IdentidadeExecucao("b" * 40, IDENTIDADE.hash_regras)
    with pytest.raises(ValueError, match="commit gravado"):
        guarda(tmp_path).retomar(outro, otimizador_outro, None, outra, PRECISAO)
    assert mesmos_tensores(outro, antes)


def test_precisao_diferente_e_recusada(tmp_path: Path) -> None:
    modelo, otimizador = novo_treino()
    guarda(tmp_path).gravar_last(
        modelo, otimizador, None, ponto(), IDENTIDADE, "float16"
    )
    with pytest.raises(ValueError, match="float16 e agora a precisão é bfloat16"):
        guarda(tmp_path).retomar(modelo, otimizador, None, IDENTIDADE, "bfloat16")


def test_gradscaler_volta_com_a_escala_gravada(tmp_path: Path) -> None:
    import torch

    modelo, otimizador = novo_treino()
    escalador = torch.amp.GradScaler("cpu", init_scale=4096.0)
    guarda(tmp_path).gravar_last(
        modelo, otimizador, escalador, ponto(), IDENTIDADE, "float16"
    )
    novo = torch.amp.GradScaler("cpu")
    assert novo.get_scale() == 65536.0
    guarda(tmp_path).retomar(modelo, otimizador, novo, IDENTIDADE, "float16")
    assert novo.get_scale() == 4096.0


def test_candidato_gravado_e_carregado(tmp_path: Path) -> None:
    modelo, _ = novo_treino()
    caixa = guarda(tmp_path)
    caixa.gravar_candidato(modelo, Candidato(7, 0.71, 0.35))
    outro, _ = novo_treino(semente=7)
    assert caixa.carregar_candidato(7, outro) == Candidato(7, 0.71, 0.35)
    assert mesmos_tensores(outro, modelo)
    with pytest.raises(FileNotFoundError, match="época 8"):
        caixa.carregar_candidato(8, outro)


def test_faxina_apaga_o_que_esta_fora_do_top(tmp_path: Path) -> None:
    modelo, _ = novo_treino()
    caixa = guarda(tmp_path)
    for epoca in (2, 3, 4):
        caixa.gravar_candidato(modelo, Candidato(epoca, 0.7, 0.45))
    (tmp_path / "candidato_e05.pt.parcial").write_bytes(b"sobra")
    (tmp_path / "last_1.pt.parcial").write_bytes(b"sobra")
    caixa.faxina_candidatos((Candidato(4, 0.7, 0.45), Candidato(2, 0.7, 0.45)))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "candidato_e02.json",
        "candidato_e02.pt",
        "candidato_e04.json",
        "candidato_e04.pt",
    ]


def test_faxina_recusa_top_sem_arquivo(tmp_path: Path) -> None:
    caixa = guarda(tmp_path)
    with pytest.raises(RuntimeError, match="época 5 está no top"):
        caixa.faxina_candidatos((Candidato(5, 0.7, 0.45),))


def test_numero_de_copias_invalido_e_recusado(tmp_path: Path) -> None:
    from concrete_crack.infrastructure.checkpoints import GuardaCheckpoints

    with pytest.raises(ValueError, match="positivo"):
        GuardaCheckpoints(tmp_path, 0)
