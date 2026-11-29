"""Capítulo 01: Introdução ao PyTorch, Laboratório e Hello World.

Tijolos reutilizáveis pela série Mente Latente:
- Detecção de dispositivo (CUDA, MPS ou CPU) e resumo de hardware;
- Cronômetro reutilizável com aquecimento e sincronização de GPU (`medir_tempo`);
- Suíte de métricas baseline de hardware (`executar_baseline_hardware`);
- Gerador determinístico e plotagem do primeiro sinal tensorial com ruído.
"""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure


def detectar_dispositivo() -> torch.device:
    """Retorna o melhor acelerador disponível: CUDA, MPS ou CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _obter_modelo_cpu() -> str:
    """Tenta ler um nome legível do processador no Linux/macOS/Windows."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for linha in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if linha.lower().startswith("model name"):
                _, _, valor = linha.partition(":")
                if valor.strip():
                    return valor.strip()
    return platform.processor() or platform.machine()


def resumo_ambiente() -> dict[str, str]:
    """Coleta metadados do ambiente para contextualizar qualquer benchmark."""
    dispositivo = detectar_dispositivo()
    info = {
        "sistema": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cpu": _obter_modelo_cpu(),
        "threads_pytorch": str(torch.get_num_threads()),
        "dispositivo": str(dispositivo),
        "gpu": "Nenhuma (CPU-only)",
    }
    if dispositivo.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        info["gpu"] = f"{props.name} ({vram_gb:.1f} GiB VRAM)"
    elif dispositivo.type == "mps":
        info["gpu"] = "Apple Silicon (MPS)"
    return info


def _sincronizar(device: torch.device | None) -> None:
    """Garante que kernels assíncronos de GPU terminaram antes de ler o relógio."""
    if device is None:
        return
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def medir_tempo(
    fn: Callable[[], object],
    repeticoes: int = 10,
    aquecimento: int = 2,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Mede o tempo de execução (em milissegundos) com warmup e sincronização.

    Args:
        fn: Função sem argumentos contendo a operação a ser cronometrada.
        repeticoes: Quantidade de medições válidas após o aquecimento.
        aquecimento: Quantidade de execuções descartadas para aquecer caches/GPU.
        device: Dispositivo PyTorch para sincronização explícita (CUDA/MPS).

    Returns:
        Dicionário com `media_ms`, `mediana_ms`, `min_ms` e `max_ms`.
    """
    if repeticoes < 1:
        raise ValueError("repeticoes deve ser >= 1")
    if aquecimento < 0:
        raise ValueError("aquecimento deve ser >= 0")

    for _ in range(aquecimento):
        fn()
    _sincronizar(device)

    tempos_ms: list[float] = []
    for _ in range(repeticoes):
        _sincronizar(device)
        inicio = time.perf_counter()
        fn()
        _sincronizar(device)
        fim = time.perf_counter()
        tempos_ms.append((fim - inicio) * 1000.0)

    return {
        "media_ms": statistics.fmean(tempos_ms),
        "mediana_ms": statistics.median(tempos_ms),
        "min_ms": min(tempos_ms),
        "max_ms": max(tempos_ms),
    }


def executar_baseline_hardware(
    device: torch.device | None = None,
    tamanho_vetor: int = 200_000,
    tamanhos_matmul: tuple[int, ...] = (512, 2048),
    repeticoes: int = 10,
    aquecimento: int = 2,
) -> dict[str, object]:
    """Executa a suíte baseline de desempenho da série Mente Latente.

    Compara:
    1. Operação element-wise (`a * b + c`) em listas Python puras vs tensor PyTorch.
    2. Multiplicação de matrizes (`matmul`) `N x N` em `float32` no dispositivo alvo.
    """
    alvo = device if device is not None else detectar_dispositivo()

    # 1. Element-wise: listas Python puras vs tensor PyTorch
    gerador = torch.Generator().manual_seed(42)
    t_a = torch.randn(tamanho_vetor, generator=gerador, dtype=torch.float32)
    t_b = torch.randn(tamanho_vetor, generator=gerador, dtype=torch.float32)
    t_c = torch.randn(tamanho_vetor, generator=gerador, dtype=torch.float32)

    lista_a = t_a.tolist()
    lista_b = t_b.tolist()
    lista_c = t_c.tolist()

    def _op_python() -> list[float]:
        return [x * y + z for x, y, z in zip(lista_a, lista_b, lista_c)]

    t_a_dev = t_a.to(alvo)
    t_b_dev = t_b.to(alvo)
    t_c_dev = t_c.to(alvo)

    def _op_pytorch() -> torch.Tensor:
        return t_a_dev * t_b_dev + t_c_dev

    metricas_py = medir_tempo(_op_python, repeticoes=repeticoes, aquecimento=aquecimento)
    metricas_pt = medir_tempo(
        _op_pytorch, repeticoes=repeticoes, aquecimento=aquecimento, device=alvo
    )

    # 2. Multiplicação de matrizes (coração das redes neurais)
    metricas_matmul: dict[str, dict[str, float]] = {}
    for n in tamanhos_matmul:
        m_a = torch.randn((n, n), generator=gerador, dtype=torch.float32).to(alvo)
        m_b = torch.randn((n, n), generator=gerador, dtype=torch.float32).to(alvo)
        metricas_matmul[f"{n}x{n}"] = medir_tempo(
            lambda a=m_a, b=m_b: a @ b,
            repeticoes=repeticoes,
            aquecimento=aquecimento,
            device=alvo,
        )

    speedup = metricas_py["mediana_ms"] / max(metricas_pt["mediana_ms"], 1e-9)

    return {
        "ambiente": resumo_ambiente(),
        "dispositivo_testado": str(alvo),
        "tamanho_vetor": tamanho_vetor,
        "elementwise_python": metricas_py,
        "elementwise_pytorch": metricas_pt,
        "speedup_elementwise": speedup,
        "matmul": metricas_matmul,
    }


def gerar_sinal_ruidoso(
    n_pontos: int = 200,
    frequencia: float = 2.0,
    nivel_ruido: float = 0.25,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gera uma onda senoidal limpa e sua versão com ruído gaussiano.

    Usa `torch.Generator` isolado para manter a reprodutibilidade sem alterar
    o estado global do gerador aleatório do PyTorch.
    """
    if n_pontos < 2:
        raise ValueError("n_pontos deve ser >= 2")
    if nivel_ruido < 0:
        raise ValueError("nivel_ruido deve ser >= 0")

    gerador = torch.Generator().manual_seed(seed)
    x = torch.linspace(0.0, 2.0 * torch.pi, steps=n_pontos, dtype=torch.float32)
    y_limpo = torch.sin(frequencia * x)
    ruido = torch.randn(n_pontos, generator=gerador, dtype=torch.float32) * nivel_ruido
    y_ruidoso = y_limpo + ruido
    return x, y_limpo, y_ruidoso


def plotar_sinal(
    x: torch.Tensor,
    y_limpo: torch.Tensor,
    y_ruidoso: torch.Tensor,
    caminho_saida: str | Path | None = None,
) -> Figure:
    """Plota o sinal senoidal limpo e os pontos com ruído usando Matplotlib."""
    fig, ax = plt.subplots(figsize=(9, 4.5))

    x_np = x.detach().cpu().numpy()
    y_limpo_np = y_limpo.detach().cpu().numpy()
    y_ruidoso_np = y_ruidoso.detach().cpu().numpy()

    ax.scatter(
        x_np,
        y_ruidoso_np,
        s=20,
        alpha=0.65,
        color="#2563eb",
        label="Amostras com ruído",
        zorder=2,
    )
    ax.plot(
        x_np,
        y_limpo_np,
        linewidth=2.2,
        color="#dc2626",
        label="Sinal original (senoide)",
        zorder=3,
    )

    ax.set_title("Hello World Tensorial: Sinal Senoidal com Ruído Gaussiano")
    ax.set_xlabel("x (radianos)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()

    if caminho_saida is not None:
        destino = Path(caminho_saida)
        destino.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino, dpi=150, bbox_inches="tight", transparent=True)

    return fig
