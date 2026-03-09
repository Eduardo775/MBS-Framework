# =============================================================================
# results/figures/figure9_complete.py — Figure 9 completa (5 modelos)
# =============================================================================
# Genera boxplots de Dice y HD para los 5 modelos:
#   - U-Net
#   - Attention U-Net
#   - DeepLabV3+
#   - ResNet-50 U-Net
#   - Proposed (Full)
#
# Requiere haber evaluado todos los modelos en test set previamente.
# Los valores individuales se guardan en:
#   /kaggle/working/results/metricas_<nombre>.pkl
# =============================================================================

import pickle, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


MODELOS = [
    {'nombre': 'unet',           'etiqueta': 'U-Net',           'color': '#90CAF9'},
    {'nombre': 'attention_unet', 'etiqueta': 'Attention U-Net', 'color': '#80CBC4'},
    {'nombre': 'deeplabv3plus',  'etiqueta': 'DeepLabV3+',      'color': '#A5D6A7'},
    {'nombre': 'resnet50_unet',  'etiqueta': 'ResNet-50 U-Net', 'color': '#FFCC80'},
    {'nombre': 'proposed',       'etiqueta': 'Proposed (Full)', 'color': '#EF9A9A'},
]


def cargar_metricas(directorio: str, nombre: str) -> dict:
    """Carga métricas guardadas en pkl."""
    ruta = os.path.join(directorio, f'metricas_{nombre}.pkl')
    with open(ruta, 'rb') as f:
        return pickle.load(f)


def generar_figure9_completa(
    directorio_metricas: str = '/kaggle/working/results',
    directorio_salida:   str = '/kaggle/working/results/figures'
):
    """
    Genera Figure 9 con boxplots de Dice y HD para los 5 modelos.

    Args:
        directorio_metricas: Directorio con archivos metricas_<nombre>.pkl
        directorio_salida:   Directorio donde guardar la figura
    """
    # Cargar métricas de todos los modelos
    datos_dice = []
    datos_hd   = []
    etiquetas  = []
    colores    = []

    for modelo in MODELOS:
        try:
            m = cargar_metricas(directorio_metricas, modelo['nombre'])
            datos_dice.append(m['dice_valores'] * 100)
            datos_hd.append(m['hd_valores'])
            etiquetas.append(modelo['etiqueta'])
            colores.append(modelo['color'])
            print(f"  ✓ {modelo['etiqueta']:20} Dice: {m['dice_valores'].mean()*100:.2f}%  HD: {m['hd_valores'].mean():.2f}px")
        except FileNotFoundError:
            print(f"  ✗ {modelo['etiqueta']:20} — métricas no encontradas, omitiendo")

    if len(datos_dice) == 0:
        print("Error: No se encontraron métricas. Ejecuta la evaluación primero.")
        return

    # ── Generar figura ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Figure 9: Distribution of metrics across test images',
                 fontsize=13, fontweight='bold')

    prop_mediana = {'color': 'black', 'linewidth': 2}

    # (a) Distribución Dice
    ax = axes[0]
    bp = ax.boxplot(
        datos_dice,
        labels=etiquetas,
        patch_artist=True,
        medianprops=prop_mediana,
        flierprops={'marker': 'o', 'markersize': 3, 'alpha': 0.5}
    )
    for patch, color in zip(bp['boxes'], colores):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_ylabel('Dice (%)', fontsize=11)
    ax.set_title('(a) Dice coefficient distribution', fontsize=11)
    ax.tick_params(axis='x', rotation=15)
    ax.grid(True, alpha=0.3, axis='y')

    # Añadir mediana como texto
    for i, datos in enumerate(datos_dice):
        ax.text(i + 1, np.median(datos) + 0.5, f'{np.median(datos):.1f}',
                ha='center', va='bottom', fontsize=7, color='black')

    # (b) Distribución HD
    ax = axes[1]
    bp = ax.boxplot(
        datos_hd,
        labels=etiquetas,
        patch_artist=True,
        medianprops=prop_mediana,
        flierprops={'marker': 'o', 'markersize': 3, 'alpha': 0.5}
    )
    for patch, color in zip(bp['boxes'], colores):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_ylabel('Hausdorff Distance (px)', fontsize=11)
    ax.set_title('(b) Hausdorff Distance distribution', fontsize=11)
    ax.tick_params(axis='x', rotation=15)
    ax.grid(True, alpha=0.3, axis='y')

    # Añadir mediana como texto
    for i, datos in enumerate(datos_hd):
        ax.text(i + 1, np.median(datos) + 0.5, f'{np.median(datos):.1f}',
                ha='center', va='bottom', fontsize=7, color='black')

    plt.tight_layout()
    os.makedirs(directorio_salida, exist_ok=True)
    ruta_salida = os.path.join(directorio_salida, 'figure9_boxplots_complete.png')
    plt.savefig(ruta_salida, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Figure 9 completa guardada en {ruta_salida}")


if __name__ == '__main__':
    generar_figure9_completa()
