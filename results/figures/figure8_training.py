# =============================================================================
# results/figures/figure8_training.py — Curvas de entrenamiento (Figure 8)
# =============================================================================
# Genera la Figure 8 del paper:
#   (a) Convergencia de L_coarse y L_ref vs épocas
#   (b) Coeficiente Dice de validación vs épocas
#   (c) Impacto del Hybrid Loss en HD (con vs sin Top-K)
# Datos: leídos del training_log.csv generado por utils/logger.py
# =============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.visualization import ESTILO_PAPER, guardar_figura


def generar_figure8(
    ruta_log_full:     str,
    ruta_log_sin_topk: str = None,
    directorio_salida: str = 'results/figures'
):
    """
    Genera Figure 8: Training dynamics.

    Args:
        ruta_log_full (str): CSV del modelo completo (con Hybrid Loss).
        ruta_log_sin_topk (str): CSV del modelo sin Top-K (solo Dice).
                                 Necesario para subplot (c).
        directorio_salida (str): Directorio donde guardar la figura.
    """
    matplotlib.rcParams.update(ESTILO_PAPER)

    # Cargar logs
    df_full = pd.read_csv(ruta_log_full)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # ── (a) Convergencia de pérdidas ──────────────────────────────────────
    ax = axes[0]
    ax.plot(df_full['epoch'], df_full['L_coarse'],
            label='$\mathcal{L}_{coarse}$', color='#2196F3', linewidth=2)
    ax.plot(df_full['epoch'], df_full['L_ref'],
            label='$\mathcal{L}_{ref}$',    color='#F44336', linewidth=2)
    ax.set_xlabel('Época')
    ax.set_ylabel('Pérdida')
    ax.set_title('(a) Convergencia de pérdidas')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── (b) Dice de validación ────────────────────────────────────────────
    ax = axes[1]
    ax.plot(df_full['epoch'], df_full['dice_val'] * 100,
            color='#4CAF50', linewidth=2)
    ax.set_xlabel('Época')
    ax.set_ylabel('Dice (%)')
    ax.set_title('(b) Dice de validación')
    ax.grid(True, alpha=0.3)

    # Marcar mejor época
    mejor_epoch = df_full['dice_val'].idxmax()
    ax.axvline(x=df_full['epoch'][mejor_epoch], color='gray',
               linestyle='--', alpha=0.5, label=f"Mejor: epoch {df_full['epoch'][mejor_epoch]}")
    ax.legend()

    # ── (c) Impacto del Hybrid Loss en HD ────────────────────────────────
    ax = axes[2]
    ax.plot(df_full['epoch'], df_full['hd_val'],
            label='Dice + Top-K (completo)', color='#F44336', linewidth=2)

    if ruta_log_sin_topk and Path(ruta_log_sin_topk).exists():
        df_sin_topk = pd.read_csv(ruta_log_sin_topk)
        ax.plot(df_sin_topk['epoch'], df_sin_topk['hd_val'],
                label='Solo Dice', color='#9E9E9E', linewidth=2, linestyle='--')

    ax.set_xlabel('Época')
    ax.set_ylabel('Hausdorff Distance (px)')
    ax.set_title('(c) Impacto del Hybrid Loss en HD')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    guardar_figura(fig, 'figure8_training_dynamics', directorio_salida)
    print("  ✓ Figure 8 generada")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--log',          type=str, required=True)
    parser.add_argument('--log_sin_topk', type=str, default=None)
    parser.add_argument('--salida',       type=str, default='results/figures')
    args = parser.parse_args()
    generar_figure8(args.log, args.log_sin_topk, args.salida)
