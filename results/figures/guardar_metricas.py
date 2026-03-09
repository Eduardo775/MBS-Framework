# =============================================================================
# results/figures/guardar_metricas.py — Guardar métricas para Figure 9
# =============================================================================
# Ejecutar después de evaluar cada modelo en test set.
# Guarda los valores individuales (dice_valores, hd_valores) en pkl
# para que figure9_complete.py pueda cargarlos.
# =============================================================================

import pickle, os
import numpy as np


def guardar_metricas_modelo(
    nombre:    str,
    resumen:   dict,
    directorio: str = '/kaggle/working/results'
):
    """
    Guarda métricas de un modelo en pkl para Figure 9 y Tabla 5.

    Args:
        nombre:     Identificador del modelo
                    ('unet' | 'attention_unet' | 'deeplabv3plus' |
                     'resnet50_unet' | 'proposed')
        resumen:    Salida de AcumuladorMetricas.resumen()
        directorio: Directorio donde guardar
    """
    os.makedirs(directorio, exist_ok=True)

    metricas = {
        'dice':         resumen['dice']['media'],
        'iou':          resumen['iou']['media'],
        'accuracy':     resumen['accuracy']['media'],
        'sensitivity':  resumen['sensitivity']['media'],
        'hd':           resumen['hausdorff']['media'],
        'asd':          resumen['asd']['media'],
        # Vectores para boxplots (Figure 9)
        'dice_valores': resumen['dice']['valores'],
        'hd_valores':   resumen['hausdorff']['valores'],
    }

    ruta = os.path.join(directorio, f'metricas_{nombre}.pkl')
    with open(ruta, 'wb') as f:
        pickle.dump(metricas, f)

    print(f"✓ Métricas de '{nombre}' guardadas en {ruta}")
    print(f"  Dice:        {metricas['dice']*100:.2f}%")
    print(f"  IoU:         {metricas['iou']*100:.2f}%")
    print(f"  Accuracy:    {metricas['accuracy']*100:.2f}%")
    print(f"  Sensitivity: {metricas['sensitivity']*100:.2f}%")
    print(f"  HD:          {metricas['hd']:.2f}px")
    print(f"  ASD:         {metricas['asd']:.2f}px")

    return metricas
