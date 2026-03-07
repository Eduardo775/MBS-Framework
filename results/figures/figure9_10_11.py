# =============================================================================
# results/figures/figure9_boxplots.py — Distribución de métricas (Figure 9)
# =============================================================================
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.visualization import guardar_figura, ESTILO_PAPER
matplotlib.rcParams.update(ESTILO_PAPER)


def generar_figure9(
    resultados_modelos: dict,
    directorio_salida:  str = 'results/figures'
):
    """
    Genera Figure 9: Boxplots de distribución de Dice y HD por modelo.

    Args:
        resultados_modelos (dict): {nombre_modelo: resumen_metricas}
                                   donde resumen viene de AcumuladorMetricas.resumen()
        directorio_salida (str): Directorio de salida.
    """
    nombres  = list(resultados_modelos.keys())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── (a) Distribución Dice ─────────────────────────────────────────────
    ax = axes[0]
    datos_dice = [
        resultados_modelos[m]['dice']['valores'] * 100
        for m in nombres
        if 'dice' in resultados_modelos[m]
    ]
    bp = ax.boxplot(datos_dice, labels=nombres, patch_artist=True,
                    medianprops={'color': 'black', 'linewidth': 2})
    colores = ['#90CAF9', '#80CBC4', '#A5D6A7', '#FFCC80', '#EF9A9A']
    for patch, color in zip(bp['boxes'], colores):
        patch.set_facecolor(color)
    ax.set_ylabel('Dice (%)')
    ax.set_title('(a) Distribución del coeficiente Dice')
    ax.tick_params(axis='x', rotation=20)
    ax.grid(True, alpha=0.3, axis='y')

    # ── (b) Distribución HD ───────────────────────────────────────────────
    ax = axes[1]
    datos_hd = [
        resultados_modelos[m]['hausdorff']['valores']
        for m in nombres
        if 'hausdorff' in resultados_modelos[m]
    ]
    bp = ax.boxplot(datos_hd, labels=nombres, patch_artist=True,
                    medianprops={'color': 'black', 'linewidth': 2})
    for patch, color in zip(bp['boxes'], colores):
        patch.set_facecolor(color)
    ax.set_ylabel('Hausdorff Distance (px)')
    ax.set_title('(b) Distribución de Hausdorff Distance')
    ax.tick_params(axis='x', rotation=20)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Figure 9: Distribución de métricas por modelo',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    guardar_figura(fig, 'figure9_boxplots', directorio_salida)
    print("  ✓ Figure 9 generada")


# =============================================================================
# results/figures/figure10_qualitative.py — Resultados cualitativos (Figure 10)
# =============================================================================

def generar_figure10(
    ruta_predicciones: str,
    directorio_salida: str = 'results/figures',
    indices_casos:     list = None
):
    """
    Genera Figure 10: Resultados cualitativos (4 filas × 5 columnas).

    Columnas: (a) Input (b) GT (c) Pc coarse (d) Pr refinado (e) |Pr - Y|

    Args:
        ruta_predicciones (str): Archivo .pkl con predicciones.
        directorio_salida (str): Directorio de salida.
        indices_casos (list): Índices de los 4 casos a mostrar.
                              Default: [0, 5, 10, 15] (fácil, difícil, artefacto, fallo)
    """
    from utils.visualization import desnormalizar_imagen, tensor_a_mascara
    import matplotlib.cm as cm

    if indices_casos is None:
        indices_casos = [0, 1, 2, 3]

    with open(ruta_predicciones, 'rb') as f:
        predicciones = pickle.load(f)

    n_casos = len(indices_casos)
    fig, axes = plt.subplots(n_casos, 5, figsize=(18, n_casos * 3.8))

    titulos_col = ['(a) Input', '(b) Ground Truth',
                   '(c) Coarse $P_c$', '(d) Refined $P_r$', '(e) Error $|P_r - Y|$']
    etiquetas_fila = ['Caso fácil', 'Bordes ambiguos', 'Artefactos densos', 'Caso de fallo']

    for fila, idx in enumerate(indices_casos):
        if idx >= len(predicciones):
            break

        pred    = predicciones[idx]
        imagen  = desnormalizar_imagen(pred['imagen'][0])
        mascara = pred['mascara'][0, 0].numpy()
        Pc      = pred['Pc'][0, 0].numpy()
        Pr      = pred['Pr'][0, 0].numpy()
        error   = np.abs(Pr - mascara)

        datos_col = [imagen, mascara, Pc, Pr, error]
        cmaps_col = [None, 'gray', 'gray', 'gray', 'hot']

        for col, (dato, cmap) in enumerate(zip(datos_col, cmaps_col)):
            ax = axes[fila, col]
            if col == 0:
                ax.imshow(dato)
            else:
                ax.imshow(dato, cmap=cmap, vmin=0, vmax=1)
            ax.axis('off')

            if fila == 0:
                ax.set_title(titulos_col[col], fontsize=10, fontweight='bold')
            if col == 0:
                ax.set_ylabel(etiquetas_fila[fila], fontsize=9, rotation=90)

    plt.suptitle('Figure 10: Resultados cualitativos', fontsize=13, fontweight='bold')
    plt.tight_layout()
    guardar_figura(fig, 'figure10_qualitative', directorio_salida)
    print("  ✓ Figure 10 generada")


# =============================================================================
# results/figures/figure11_attention.py — Mapas de atención (Figure 11)
# =============================================================================

def generar_figure11(
    ruta_predicciones: str,
    directorio_salida: str = 'results/figures',
    indices_casos:     list = None
):
    """
    Genera Figure 11: Mapas de atención AG1, AG2 y ω MFR (4 filas × 5 columnas).

    Columnas: (a) Input (b) GT (c) αAG1 (d) αAG2 (e) ω MFR

    Args:
        ruta_predicciones (str): Archivo .pkl con predicciones.
        directorio_salida (str): Directorio de salida.
        indices_casos (list): Índices de los 4 casos.
    """
    import cv2
    from utils.visualization import desnormalizar_imagen, superponer_mapa_calor

    if indices_casos is None:
        indices_casos = [0, 1, 2, 3]

    with open(ruta_predicciones, 'rb') as f:
        predicciones = pickle.load(f)

    n_casos = len(indices_casos)
    fig, axes = plt.subplots(n_casos, 5, figsize=(18, n_casos * 3.8))

    titulos_col = [
        '(a) Input', '(b) GT',
        r'(c) $\alpha_{AG1}$', r'(d) $\alpha_{AG2}$',
        r'(e) $\omega$ MFR'
    ]

    for fila, idx in enumerate(indices_casos):
        if idx >= len(predicciones):
            break

        pred    = predicciones[idx]
        imagen  = desnormalizar_imagen(pred['imagen'][0])
        mascara = pred['mascara'][0, 0].numpy()

        # Mapas de atención
        ag1     = pred['alpha_ag1'][0, 0].numpy()
        ag2     = pred['alpha_ag2'][0, 0].numpy()
        omega   = pred['omega'][0].numpy().mean()  # Escalar para visualización

        # Crear mapa de ω promediado espacialmente
        H, W = imagen.shape[:2]
        omega_map = np.full((H, W), float(pred['omega'][0].numpy().mean()))

        datos_col = [imagen, mascara, ag1, ag2, omega_map]

        for col, dato in enumerate(datos_col):
            ax = axes[fila, col]
            if col == 0:
                ax.imshow(dato)
            elif col == 1:
                ax.imshow(dato, cmap='gray')
            else:
                # Superponer mapa de calor sobre imagen
                calor = superponer_mapa_calor(imagen, dato, alpha=0.6, cmap='jet')
                ax.imshow(calor)
            ax.axis('off')

            if fila == 0:
                ax.set_title(titulos_col[col], fontsize=10, fontweight='bold')

    plt.suptitle('Figure 11: Visualización de mapas de atención',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    guardar_figura(fig, 'figure11_attention_maps', directorio_salida)
    print("  ✓ Figure 11 generada")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred',   type=str, required=True)
    parser.add_argument('--salida', type=str, default='results/figures')
    args = parser.parse_args()

    generar_figure10(args.pred, args.salida)
    generar_figure11(args.pred, args.salida)
