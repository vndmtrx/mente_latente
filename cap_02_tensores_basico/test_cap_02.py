"""Testes automatizados do Capítulo 02: Entendendo os Tensores antes das Redes Neurais (e 6 exercícios)."""

from pathlib import Path

import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

from cap_02_tensores_basico import (
    comparar_memoria_1d,
    criar_grade_temperaturas,
    criar_ponte_numpy,
    descrever_tensor,
    plotar_distribuicoes_criacao,
    plotar_mapa_temperaturas,
    plotar_resumo_eixos,
    resumir_temperaturas_por_eixo,
)


def test_descrever_tensor_escalar_e_matriz() -> None:
    escalar = torch.tensor(18.5, dtype=torch.float32)
    info_escalar = descrever_tensor(escalar)
    assert info_escalar["shape"] == ()
    assert info_escalar["ndim"] == 0
    assert info_escalar["numel"] == 1
    assert info_escalar["element_size_bytes"] == 4
    assert info_escalar["bytes_totais"] == 4

    matriz = torch.zeros((3, 4), dtype=torch.float64)
    info_matriz = descrever_tensor(matriz)
    assert info_matriz["shape"] == (3, 4)
    assert info_matriz["ndim"] == 2
    assert info_matriz["numel"] == 12
    assert info_matriz["element_size_bytes"] == 8
    assert info_matriz["bytes_totais"] == 96


def test_comparar_memoria_1d_honesta() -> None:
    stats = comparar_memoria_1d(n=10_000)
    assert stats["n"] == 10_000
    assert stats["bytes_numpy_float32"] == 40_000
    assert stats["bytes_tensor_float32"] == 40_000
    assert stats["bytes_lista_python"] > stats["bytes_tensor_float32"] * 5
    assert stats["fator_lista_vs_tensor"] > 5.0


def test_criar_ponte_numpy_compartilhamento_e_clone() -> None:
    arr, tensor_compartilhado = criar_ponte_numpy([1.0, 2.0, 3.0])
    tensor_isolado = tensor_compartilhado.clone()

    arr *= 10.0
    assert torch.allclose(tensor_compartilhado, torch.tensor([10.0, 20.0, 30.0]))
    assert torch.allclose(tensor_isolado, torch.tensor([1.0, 2.0, 3.0]))


def test_grade_temperaturas_e_resumo_por_eixo() -> None:
    grade = criar_grade_temperaturas()

    assert grade["escalar_0d"].shape == ()
    assert grade["dia_1d"].shape == (24,)
    assert grade["cidades_2d"].shape == (3, 24)
    assert grade["semana_3d"].shape == (7, 3, 24)
    assert grade["mes_4d"].shape == (4, 7, 3, 24)

    resumo = resumir_temperaturas_por_eixo(grade["cidades_2d"])
    assert resumo["media_geral"].shape == ()
    assert resumo["media_por_cidade"].shape == (3,)
    assert resumo["media_por_hora"].shape == (24,)
    assert resumo["media_por_cidade"][0] < resumo["media_por_cidade"][1] < resumo["media_por_cidade"][2]


def test_quebras_intencionais_dtype_shape_e_item() -> None:
    inteiros = torch.tensor([10, 20, 30])
    assert inteiros.dtype == torch.int64
    with pytest.raises(NotImplementedError):
        _ = inteiros.mean()

    t64 = torch.from_numpy(np.array([[1.0, 2.0]]))
    pesos32 = torch.ones((2, 1), dtype=torch.float32)
    assert t64.dtype == torch.float64
    with pytest.raises(RuntimeError):
        _ = t64 @ pesos32
    assert torch.equal(t64.to(torch.float32) @ pesos32, torch.tensor([[3.0]]))

    a = torch.ones((2, 3), dtype=torch.float32)
    b = torch.ones((3, 2), dtype=torch.float32)
    with pytest.raises(RuntimeError):
        _ = a + b

    with pytest.raises(RuntimeError):
        _ = inteiros.item()


def test_plotar_graficos_salvam_pngs(tmp_path: Path) -> None:
    grade = criar_grade_temperaturas()
    resumo = resumir_temperaturas_por_eixo(grade["cidades_2d"])
    mapa_path = tmp_path / "mapa.png"
    dist_path = tmp_path / "dist.png"
    eixos_path = tmp_path / "eixos.png"

    fig1 = plotar_mapa_temperaturas(grade["cidades_2d"], caminho_saida=mapa_path)
    fig2 = plotar_distribuicoes_criacao(n=500, seed=42, caminho_saida=dist_path)
    fig3 = plotar_resumo_eixos(resumo, caminho_saida=eixos_path)

    assert mapa_path.exists() and mapa_path.stat().st_size > 0
    assert dist_path.exists() and dist_path.stat().st_size > 0
    assert eixos_path.exists() and eixos_path.stat().st_size > 0

    matplotlib.pyplot.close(fig1)
    matplotlib.pyplot.close(fig2)
    matplotlib.pyplot.close(fig3)


# ---------------------------------------------------------------------------
# Validação integral das soluções dos 6 exercícios do post
# ---------------------------------------------------------------------------


def test_exercicio_01_bateria_int64_para_float32() -> None:
    leituras_int = torch.tensor([98, 95, 91, 86])
    assert leituras_int.dtype == torch.int64
    with pytest.raises(NotImplementedError):
        _ = leituras_int.mean()

    leituras = leituras_int.to(torch.float32)
    media = leituras.mean()
    assert media.ndim == 0
    assert media.item() == 92.5
    assert isinstance(media.item(), float)


def test_exercicio_02_moldes_like_com_generator() -> None:
    gerador = torch.Generator().manual_seed(7)
    pesos = torch.randn((3, 4), generator=gerador)
    zeros = torch.zeros_like(pesos)

    assert pesos.shape == (3, 4) and pesos.dtype == torch.float32
    assert zeros.shape == (3, 4) and zeros.dtype == torch.float32
    assert torch.equal(zeros, torch.zeros((3, 4)))

    ids = torch.tensor([10, 20, 30])
    uns_int = torch.ones_like(ids)
    uns_float = torch.ones_like(ids, dtype=torch.float32)
    assert uns_int.dtype == torch.int64
    assert uns_float.dtype == torch.float32
    assert torch.equal(uns_float, torch.ones(3, dtype=torch.float32))


def test_exercicio_03_elementwise_contra_matmul() -> None:
    X = torch.tensor([[1.0, 0.0, 2.0], [-1.0, 3.0, 1.0]])
    Y = torch.tensor([[2.0, 1.0], [0.0, 4.0], [-1.0, 2.0]])

    assert X.shape == (2, 3)
    assert Y.shape == (3, 2)

    with pytest.raises(RuntimeError):
        _ = X * Y

    produto = X @ Y
    assert produto.shape == (2, 2)
    assert torch.equal(produto, torch.tensor([[0.0, 5.0], [-3.0, 13.0]]))


def test_exercicio_04_boletim_2d_tesoura_no_shape() -> None:
    notas = torch.tensor([
        [8.0, 7.0, 9.0],
        [6.0, 8.0, 7.0],
        [9.0, 9.0, 9.0],
        [5.0, 6.0, 7.0],
    ])
    assert notas.shape == (4, 3)

    media_geral = notas.mean().item()
    media_por_aluno = notas.mean(dim=1)
    media_por_prova = notas.mean(dim=0)

    assert media_geral == 7.5
    assert media_por_aluno.shape == (4,)
    assert torch.equal(media_por_aluno, torch.tensor([8.0, 7.0, 9.0, 6.0]))
    assert media_por_prova.shape == (3,)
    assert torch.equal(media_por_prova, torch.tensor([7.0, 7.5, 8.0]))


def test_exercicio_05_ponte_audio_numpy_e_clone() -> None:
    amostras_np = np.array([0.2, -0.4, 0.8, -0.6, 1.0], dtype=np.float32)
    t_compartilhado = torch.from_numpy(amostras_np)
    t_protegido = t_compartilhado.clone()

    amostras_np *= 0.5

    assert torch.allclose(t_compartilhado, torch.tensor([0.1, -0.2, 0.4, -0.3, 0.5]))
    assert torch.allclose(t_protegido, torch.tensor([0.2, -0.4, 0.8, -0.6, 1.0]))

    amostras_padrao = np.array([0.2, -0.4, 0.8, -0.6, 1.0])
    assert torch.from_numpy(amostras_padrao).dtype == torch.float64


def test_exercicio_06_orcamento_memoria_4d() -> None:
    lote_f16 = torch.zeros((32, 3, 64, 64), dtype=torch.float16)
    lote_f32 = torch.zeros((32, 3, 64, 64), dtype=torch.float32)
    lote_f64 = torch.zeros((32, 3, 64, 64), dtype=torch.float64)

    assert lote_f32.ndim == 4
    assert lote_f32.numel() == 393_216

    bytes_f16 = lote_f16.element_size() * lote_f16.numel()
    bytes_f32 = lote_f32.element_size() * lote_f32.numel()
    bytes_f64 = lote_f64.element_size() * lote_f64.numel()

    assert bytes_f16 == 786_432
    assert bytes_f32 == 1_572_864
    assert bytes_f64 == 3_145_728
    assert bytes_f16 * 2 == bytes_f32
    assert bytes_f64 == bytes_f32 * 2
