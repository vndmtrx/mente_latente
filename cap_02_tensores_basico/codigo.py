"""Capítulo 02: Tensores no PyTorch: Criação, shape e dtype.

Tijolos reutilizáveis pela série Mente Latente:
- Inspeção padronizada de atributos tensoriais (`descrever_tensor`);
- Medição honesta de memória RAM (`comparar_memoria_1d`);
- Ponte zero-copy na CPU entre NumPy e PyTorch (`criar_ponte_numpy`);
- Grade hierárquica de temperaturas 0D..4D (`criar_grade_temperaturas`) e
  resumo por eixos (`resumir_temperaturas_por_eixo`);
- Gráficos transparentes compatíveis com `.plot-invert` (`plotar_mapa_temperaturas`
  e `plotar_distribuicoes_criacao`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
from matplotlib.figure import Figure


def descrever_tensor(t: torch.Tensor) -> dict[str, object]:
    """Retorna os metadados estruturais e o tamanho do buffer de um tensor."""
    return {
        "shape": tuple(t.shape),
        "ndim": t.ndim,
        "dtype": str(t.dtype),
        "device": str(t.device),
        "numel": t.numel(),
        "element_size_bytes": t.element_size(),
        "bytes_totais": t.element_size() * t.nelement(),
    }


def comparar_memoria_1d(n: int = 100_000) -> dict[str, object]:
    """Compara o custo real de memória (RAM) entre lista Python, NumPy e PyTorch.

    Usa `n` valores distintos (`float(i)`) e deduplica IDs de objetos para evitar
    distorções causadas por referências repetidas (como `[0.0] * n`).
    """
    if n < 1:
        raise ValueError("n deve ser >= 1")

    lista = [float(i) for i in range(n)]
    vistos: set[int] = set()
    bytes_elementos = 0
    for item in lista:
        obj_id = id(item)
        if obj_id not in vistos:
            vistos.add(obj_id)
            bytes_elementos += sys.getsizeof(item)
    bytes_lista = sys.getsizeof(lista) + bytes_elementos

    arr_np = np.arange(n, dtype=np.float32)
    t_pt = torch.arange(n, dtype=torch.float32)

    bytes_np = int(arr_np.nbytes)
    bytes_pt = int(t_pt.element_size() * t_pt.nelement())

    return {
        "n": n,
        "bytes_lista_python": bytes_lista,
        "bytes_numpy_float32": bytes_np,
        "bytes_tensor_float32": bytes_pt,
        "fator_lista_vs_tensor": bytes_lista / bytes_pt,
    }


def criar_ponte_numpy(
    valores: list[float],
    dtype: npt.DTypeLike = np.float32,
) -> tuple[np.ndarray, torch.Tensor]:
    """Cria um array NumPy e um tensor PyTorch compartilhando a mesma RAM na CPU."""
    arr = np.array(valores, dtype=dtype)
    tensor = torch.from_numpy(arr)
    return arr, tensor


def criar_grade_temperaturas(
    caminho_json: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Carrega o recorte real do INMET 2026 (16/06 a 13/07) em tensores 0D..4D."""
    origem = (
        Path(caminho_json)
        if caminho_json is not None
        else Path(__file__).with_name("dados_inmet_2026.json")
    )
    dados = json.loads(origem.read_text(encoding="utf-8"))

    mes_4d = torch.tensor(dados["temperaturas_4d"], dtype=torch.float32)
    semana_3d = mes_4d[3].clone()
    cidades_2d = mes_4d[3, 6].clone()
    dia_1d = cidades_2d[0].clone()
    escalar_0d = cidades_2d[0, 15].clone()

    return {
        "escalar_0d": escalar_0d,
        "dia_1d": dia_1d,
        "cidades_2d": cidades_2d,
        "semana_3d": semana_3d,
        "mes_4d": mes_4d,
    }


def resumir_temperaturas_por_eixo(matriz_2d: torch.Tensor) -> dict[str, torch.Tensor]:
    """Calcula média global, por cidade (dim=1) e por hora (dim=0) em matriz 2D."""
    if matriz_2d.ndim != 2:
        raise ValueError(f"Esperado tensor 2D, recebido ndim={matriz_2d.ndim}")

    return {
        "media_geral": matriz_2d.mean(),
        "media_por_cidade": matriz_2d.mean(dim=1),
        "media_por_hora": matriz_2d.mean(dim=0),
    }


def _salvar_figura(fig: Figure, caminho_saida: str | Path | None) -> None:
    """Salva figura Matplotlib com transparência para compatibilidade com `.plot-invert`."""
    if caminho_saida is None:
        return
    destino = Path(caminho_saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150, bbox_inches="tight", transparent=True)


def plotar_mapa_temperaturas(
    matriz_2d: torch.Tensor,
    cidades: tuple[str, ...] = ("Curitiba", "Uberlândia", "Palmas"),
    caminho_saida: str | Path | None = None,
    titulo: str = "Mapa de Temperaturas 2D — INMET (13/07/2026, 3 cidades x 24h)",
) -> Figure:
    """Plota um heatmap 2D limpo de temperaturas (cidades x horas)."""
    if matriz_2d.ndim != 2:
        raise ValueError(f"Esperado tensor 2D, recebido ndim={matriz_2d.ndim}")

    dados = matriz_2d.detach().cpu().numpy()
    n_cidades, n_horas = dados.shape

    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(dados, aspect="auto", cmap="coolwarm")

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Temperatura (°C)")

    ticks_horas = list(range(0, n_horas, 3))
    ax.set_xticks(ticks_horas)
    ax.set_xticklabels([f"{h}h" for h in ticks_horas])
    ax.set_yticks(range(n_cidades))
    ax.set_yticklabels(list(cidades[:n_cidades]))

    ax.set_title(titulo)
    ax.set_xlabel("Hora do dia")
    fig.tight_layout()

    _salvar_figura(fig, caminho_saida)
    return fig


def plotar_distribuicoes_criacao(
    n: int = 10_000,
    seed: int = 42,
    caminho_saida: str | Path | None = None,
) -> Figure:
    """Compara lado a lado as distribuições de `torch.rand` e `torch.randn`."""
    if n < 10:
        raise ValueError("n deve ser >= 10")

    gerador = torch.Generator().manual_seed(seed)
    amostras_rand = torch.rand(n, generator=gerador, dtype=torch.float32).detach().cpu().numpy()
    amostras_randn = torch.randn(n, generator=gerador, dtype=torch.float32).detach().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].hist(amostras_rand, bins=25, color="#2563eb", alpha=0.75, edgecolor="#1e3a8a")
    axes[0].axvline(
        float(amostras_rand.mean()),
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Média = {amostras_rand.mean():.3f}",
    )
    axes[0].set_title(f"torch.rand({n:,}): Uniforme [0, 1)")
    axes[0].set_xlabel("Valor gerado")
    axes[0].set_ylabel("Frequência")
    axes[0].margins(y=0.18)
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].hist(amostras_randn, bins=40, color="#16a34a", alpha=0.75, edgecolor="#14532d")
    axes[1].axvline(
        float(amostras_randn.mean()),
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Média = {amostras_randn.mean():.3f}",
    )
    axes[1].set_title(f"torch.randn({n:,}): Normal Padrão (μ=0, σ=1)")
    axes[1].set_xlabel("Valor gerado")
    axes[1].set_ylabel("Frequência")
    axes[1].margins(y=0.15)
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(frameon=False, loc="upper right")

    fig.tight_layout()
    _salvar_figura(fig, caminho_saida)
    return fig


def plotar_resumo_eixos(
    resumo: dict[str, torch.Tensor],
    cidades: tuple[str, ...] = ("Curitiba", "Uberlândia", "Palmas"),
    caminho_saida: str | Path | None = None,
) -> Figure:
    """Compara visualmente `mean(dim=1)` (por cidade) e `mean(dim=0)` (por hora)."""
    media_geral = float(resumo["media_geral"].detach().cpu().item())
    por_cidade = resumo["media_por_cidade"].detach().cpu().numpy()
    por_hora = resumo["media_por_hora"].detach().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    cores_cidades = ["#2563eb", "#d97706", "#dc2626"][: len(por_cidade)]
    barras = axes[0].bar(list(cidades[: len(por_cidade)]), por_cidade, color=cores_cidades, alpha=0.85)
    axes[0].axhline(
        media_geral,
        color="#9333ea",
        linestyle="--",
        linewidth=1.8,
        label=f"Média geral = {media_geral:.2f} °C",
    )
    for barra, valor in zip(barras, por_cidade):
        axes[0].text(
            barra.get_x() + barra.get_width() / 2.0,
            valor + 0.6,
            f"{valor:.1f} °C",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_title("mean(dim=1) -> shape (3,)")
    axes[0].set_ylabel("Temperatura média (°C)")
    axes[0].margins(y=0.18)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.3)
    axes[0].legend(frameon=False, loc="upper left")

    horas = list(range(len(por_hora)))
    axes[1].plot(horas, por_hora, color="#16a34a", linewidth=2.2, marker="o", markersize=4, label="Média horária")
    axes[1].axhline(
        media_geral,
        color="#9333ea",
        linestyle="--",
        linewidth=1.8,
        label=f"Média geral = {media_geral:.2f} °C",
    )
    ticks_horas = list(range(0, len(por_hora), 3))
    axes[1].set_xticks(ticks_horas)
    axes[1].set_xticklabels([f"{h}h" for h in ticks_horas])
    axes[1].set_title("mean(dim=0) -> shape (24,)")
    axes[1].set_xlabel("Hora do dia")
    axes[1].set_ylabel("Temperatura média (°C)")
    axes[1].margins(y=0.18)
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _salvar_figura(fig, caminho_saida)
    return fig
