"""API pública do Capítulo 02: Tensores no PyTorch: Criação, shape e dtype."""

from .codigo import (
    comparar_memoria_1d,
    criar_grade_temperaturas,
    criar_ponte_numpy,
    descrever_tensor,
    plotar_distribuicoes_criacao,
    plotar_mapa_temperaturas,
    plotar_resumo_eixos,
    resumir_temperaturas_por_eixo,
)

__all__ = [
    "descrever_tensor",
    "comparar_memoria_1d",
    "criar_ponte_numpy",
    "criar_grade_temperaturas",
    "resumir_temperaturas_por_eixo",
    "plotar_mapa_temperaturas",
    "plotar_distribuicoes_criacao",
    "plotar_resumo_eixos",
]
