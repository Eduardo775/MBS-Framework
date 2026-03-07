# =============================================================================
# results/figures/figure7_mfr_weights.py — Pesos de atención MFR (Figure 7)
# =============================================================================
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.visualization import desnormalizar_imagen, guardar_figura, ESTILO_PAPER
import matplotlib
matplotlib.rcParams.update(ESTILO_PAPER)


def generar_figure7(
    ruta_predicciones: str,
    directorio_salida: str = 'results/figures',
    n_casos:           int = 4
):
    """
    Genera Figure 7: Visualización de pesos de atención MFR (ω).

    Muestra para N casos representativos:
      - Izquierda: gráfica de barras de ω por canal
        (rojo: ω > 0.7 amplificado, azul: ω < 0.3 suprimido)
      - Derecha: top-5 canales más activados/suprimidos superpuestos en imagen

    Args:
        ruta_predicciones (str): Archivo .pkl con predicciones guardadas.
        directorio_salida (str): Directorio de salida.
        n_casos (int): Número de casos a mostrar (default: 4).
    """
    with open(ruta_predicciones, 'rb') as f:
        predicciones = pickle.load(f)

    fig, axes = plt.subplots(n_casos, 2, figsize=(14, n_casos * 3.5))
    etiquetas_casos = [
        'Caso fácil (row 1)',
        'Caso difícil — bordes ambiguos (row 2)',
        'Caso con artefactos densos (row 3)',
        'Caso de fallo (row 4)'
    ]

    for i in range(min(n_casos, len(predicciones))):
        pred  = predicciones[i]
        omega = pred['omega'][0].numpy()   # (C_e,) = (1024,)
        imagen = desnormalizar_imagen(pred['imagen'][0])

        # ── Gráfica de barras ────────────────────────────────────────────
        ax_bar = axes[i, 0]
        canales = np.arange(len(omega))
        colores = ['#F44336' if w > 0.7 else ('#2196F3' if w < 0.3 else '#9E9E9E')
                   for w in omega]
        ax_bar.bar(canales, omega, color=colores, width=1.0, alpha=0.8)
        ax_bar.axhline(y=0.7, color='#F44336', linestyle='--', alpha=0.5, linewidth=1)
        ax_bar.axhline(y=0.3, color='#2196F3', linestyle='--', alpha=0.5, linewidth=1)
        ax_bar.axhline(y=0.5, color='black',   linestyle=':', alpha=0.3, linewidth=1,
                       label='Umbral neutro (0.5)')
        ax_bar.set_xlabel('Canal')
        ax_bar.set_ylabel('ω')
        ax_bar.set_title(f'{etiquetas_casos[i]}')
        ax_bar.set_ylim(0, 1)
        ax_bar.legend(fontsize=8)

        # ── Imagen con anotación ─────────────────────────────────────────
        ax_img = axes[i, 1]
        n_amplificados = int((omega > 0.7).sum())
        n_suprimidos   = int((omega < 0.3).sum())
        ax_img.imshow(imagen)
        ax_img.set_title(
            f'Amplificados (ω>0.7): {n_amplificados} | '
            f'Suprimidos (ω<0.3): {n_suprimidos}',
            fontsize=9
        )
        ax_img.axis('off')

    plt.suptitle('Figure 7: Distribución de pesos de atención MFR (ω)',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    guardar_figura(fig, 'figure7_mfr_weights', directorio_salida)
    print("  ✓ Figure 7 generada")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred',   type=str, required=True)
    parser.add_argument('--salida', type=str, default='results/figures')
    args = parser.parse_args()
    generar_figure7(args.pred, args.salida)
