"""API pública do Capítulo 01: Introdução ao PyTorch, Laboratório e Hello World."""

from .codigo import (
    detectar_dispositivo,
    executar_baseline_hardware,
    gerar_sinal_ruidoso,
    medir_tempo,
    plotar_sinal,
    resumo_ambiente,
)

__all__ = [
    "detectar_dispositivo",
    "resumo_ambiente",
    "medir_tempo",
    "executar_baseline_hardware",
    "gerar_sinal_ruidoso",
    "plotar_sinal",
]
