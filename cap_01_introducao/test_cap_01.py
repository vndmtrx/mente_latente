"""Testes automatizados do Capítulo 01: Introdução ao PyTorch e Laboratório."""

from pathlib import Path

import matplotlib
import pytest
import torch

matplotlib.use("Agg")

from cap_01_introducao import (
    detectar_dispositivo,
    executar_baseline_hardware,
    gerar_sinal_ruidoso,
    medir_tempo,
    plotar_sinal,
    resumo_ambiente,
)


def test_detectar_dispositivo_valido() -> None:
    dispositivo = detectar_dispositivo()
    assert isinstance(dispositivo, torch.device)
    assert dispositivo.type in {"cpu", "cuda", "mps"}


def test_resumo_ambiente_campos_obrigatorios() -> None:
    info = resumo_ambiente()
    chaves = {"sistema", "python", "pytorch", "cpu", "threads_pytorch", "dispositivo", "gpu"}
    assert chaves.issubset(info.keys())
    assert info["pytorch"] == torch.__version__


def test_medir_tempo_estatisticas_consistentes() -> None:
    chamadas = 0

    def _trabalho() -> int:
        nonlocal chamadas
        chamadas += 1
        return sum(range(100))

    stats = medir_tempo(_trabalho, repeticoes=5, aquecimento=2)
    assert chamadas == 7
    assert stats["min_ms"] > 0.0
    assert stats["min_ms"] <= stats["mediana_ms"] <= stats["max_ms"]
    assert stats["min_ms"] <= stats["media_ms"] <= stats["max_ms"]


def test_medir_tempo_valida_parametros() -> None:
    with pytest.raises(ValueError):
        medir_tempo(lambda: None, repeticoes=0)
    with pytest.raises(ValueError):
        medir_tempo(lambda: None, aquecimento=-1)


def test_gerar_sinal_ruidoso_reprodutibilidade_e_shapes() -> None:
    x1, y_limpo1, y_ruido1 = gerar_sinal_ruidoso(n_pontos=120, frequencia=3.0, nivel_ruido=0.2, seed=7)
    x2, y_limpo2, y_ruido2 = gerar_sinal_ruidoso(n_pontos=120, frequencia=3.0, nivel_ruido=0.2, seed=7)
    _, _, y_ruido_outra_seed = gerar_sinal_ruidoso(n_pontos=120, frequencia=3.0, nivel_ruido=0.2, seed=99)

    assert x1.shape == (120,)
    assert y_limpo1.shape == (120,)
    assert y_ruido1.shape == (120,)
    assert torch.equal(x1, x2)
    assert torch.equal(y_limpo1, y_limpo2)
    assert torch.equal(y_ruido1, y_ruido2)
    assert not torch.equal(y_ruido1, y_ruido_outra_seed)


def test_gerar_sinal_ruidoso_sem_ruido() -> None:
    _, y_limpo, y_ruidoso = gerar_sinal_ruidoso(n_pontos=50, nivel_ruido=0.0, seed=42)
    assert torch.equal(y_limpo, y_ruidoso)


def test_executar_baseline_hardware_estrutura() -> None:
    resultado = executar_baseline_hardware(
        device=torch.device("cpu"),
        tamanho_vetor=1_000,
        tamanhos_matmul=(32, 64),
        repeticoes=2,
        aquecimento=1,
    )
    assert resultado["dispositivo_testado"] == "cpu"
    assert resultado["speedup_elementwise"] > 0.0
    assert "32x32" in resultado["matmul"]
    assert "64x64" in resultado["matmul"]
    assert resultado["matmul"]["32x32"]["mediana_ms"] > 0.0


def test_plotar_sinal_salva_png(tmp_path: Path) -> None:
    x, y_limpo, y_ruidoso = gerar_sinal_ruidoso(n_pontos=60, seed=1)
    destino = tmp_path / "grafico.png"
    fig = plotar_sinal(x, y_limpo, y_ruidoso, caminho_saida=destino)
    assert destino.exists()
    assert destino.stat().st_size > 0
    matplotlib.pyplot.close(fig)
