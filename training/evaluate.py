# =============================================================================
# training/evaluate.py — Evaluación completa del MBS-Framework
# =============================================================================
# Genera todas las métricas necesarias para las Tablas 5, 6 y 9 del paper.
# También guarda predicciones para las Figuras 10 y 11.
# =============================================================================

import sys
import yaml
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List

sys.path.append(str(Path(__file__).parent.parent))

from models.framework  import MBSFramework
from data.dataset       import crear_dataloaders
from utils.metrics      import (
    calcular_todas_metricas, AcumuladorMetricas, test_wilcoxon
)
from utils.checkpoints  import cargar_checkpoint


@torch.no_grad()
def evaluar_dataset(
    framework:    MBSFramework,
    loader:       torch.utils.data.DataLoader,
    config:       dict,
    dispositivo:  torch.device,
    nombre:       str = "Dataset",
    guardar_pred: bool = False
) -> Dict:
    """
    Evalúa el framework en un dataset completo.

    Calcula todas las métricas del paper (Tablas 5 y 6) y
    opcionalmente guarda predicciones para análisis cualitativo.

    Args:
        framework: MBSFramework en modo eval.
        loader: DataLoader del dataset a evaluar.
        config: Configuración.
        dispositivo: torch.device.
        nombre: Nombre del dataset para logging.
        guardar_pred: Si True, guarda Pc, Pr, Fe, omega para visualización.

    Returns:
        dict con resumen de métricas y (opcionalmente) predicciones guardadas.
    """
    framework.eval()

    acumulador = AcumuladorMetricas()
    predicciones_guardadas = []

    umbral = config['evaluacion']['umbral_binario']

    barra = tqdm(loader, desc=f"  Evaluando {nombre}")

    for i, (imagenes, mascaras) in enumerate(barra):
        imagenes = imagenes.to(dispositivo, non_blocking=True)
        mascaras = mascaras.to(dispositivo, non_blocking=True)

        # Forward pass completo
        salidas = framework(imagenes, modo='train')   # train para obtener Pc, omega
        Pr      = salidas['Pr']
        Pc      = salidas['Pc']

        # Métricas por imagen
        acumulador.actualizar_por_imagen(Pr.cpu(), mascaras.cpu(), umbral)

        # Guardar primeras N imágenes para figuras cualitativas
        if guardar_pred and i < 20:
            alpha_ag1, alpha_ag2, _ = framework.enhanced_sn.obtener_mapas_atencion()
            predicciones_guardadas.append({
                'imagen':    imagenes.cpu(),
                'mascara':   mascaras.cpu(),
                'Pc':        Pc.cpu(),
                'Pr':        Pr.cpu(),
                'omega':     salidas['omega'].cpu(),
                'alpha_ag1': alpha_ag1.cpu(),
                'alpha_ag2': alpha_ag2.cpu(),
            })

    resumen = acumulador.resumen()

    # Imprimir resultados
    print(f"\n  ── Resultados {nombre} ──────────────────────────")
    print(f"  {'Métrica':<15} {'Media':>8} ± {'Std':>6}  {'Mediana':>8}")
    print(f"  {'-'*48}")
    for metrica, stats in resumen.items():
        if metrica == 'valores':
            continue
        m = 100 if metrica in ['dice','iou','accuracy','sensitivity','specificity'] else 1
        u = '%' if m == 100 else 'px'
        print(
            f"  {metrica:<15} "
            f"{stats['media']*m:>7.2f}{u} ± "
            f"{stats['std']*m:>5.2f}  "
            f"{stats['mediana']*m:>7.2f}{u}"
        )

    return {
        'resumen':        resumen,
        'predicciones':   predicciones_guardadas
    }


def generar_tabla_latex(
    resultados_modelos: Dict[str, Dict],
    nombre_tabla:       str
) -> str:
    """
    Genera código LaTeX de tabla de resultados lista para copiar al paper.

    Args:
        resultados_modelos: Dict {nombre_modelo: resumen_metricas}.
        nombre_tabla: Nombre descriptivo para el comentario.

    Returns:
        str: Código LaTeX completo de la tabla.
    """
    metricas_orden = ['dice', 'iou', 'accuracy', 'sensitivity', 'hausdorff', 'asd']

    lineas = [
        f"% {nombre_tabla}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Dice (\%)} & \textbf{IoU (\%)} & "
        r"\textbf{Acc (\%)} & \textbf{Sen (\%)} & "
        r"\textbf{HD (px)$\downarrow$} & \textbf{ASD (px)$\downarrow$} \\",
        r"\midrule"
    ]

    # Encontrar mejores valores por columna
    mejores = {}
    for metrica in metricas_orden:
        vals = [r['resumen'][metrica]['media'] for r in resultados_modelos.values()
                if metrica in r['resumen']]
        if metrica in ['hausdorff', 'asd']:
            mejores[metrica] = min(vals) if vals else None
        else:
            mejores[metrica] = max(vals) if vals else None

    for nombre, resultado in resultados_modelos.items():
        fila = [nombre]
        for metrica in metricas_orden:
            if metrica not in resultado['resumen']:
                fila.append('--')
                continue
            val = resultado['resumen'][metrica]['media']
            m   = 100 if metrica in ['dice','iou','accuracy','sensitivity'] else 1
            val_str = f"{val*m:.2f}"

            # Negritas para mejor resultado
            if mejores.get(metrica) is not None and abs(val - mejores[metrica]) < 1e-6:
                val_str = r"\textbf{" + val_str + "}"
            fila.append(val_str)

        lineas.append(" & ".join(fila) + r" \\")

    lineas += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lineas)


def evaluar_completo(config_path: str = 'config.yaml', checkpoint: str = None):
    """
    Evaluación completa del MBS-Framework en ISIC 2018 y PH2.

    Genera:
        - Tabla 5: Resultados ISIC 2018 (CSV + LaTeX)
        - Tabla 6: Resultados PH2 (CSV + LaTeX)
        - Predicciones guardadas para Figuras 10 y 11
        - Distribuciones por imagen para Figura 9 y Tabla 9

    Args:
        config_path (str): Ruta a config.yaml.
        checkpoint  (str): Ruta al best_model.pth. Si None, usa default.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dispositivo = torch.device(
        config['gpu']['dispositivo'] if torch.cuda.is_available() else 'cpu'
    )

    # Cargar modelo
    framework = MBSFramework(config).to(dispositivo)
    ruta_ckpt = checkpoint or str(
        Path(config['rutas']['checkpoints']) / 'best_model.pth'
    )
    cargar_checkpoint(ruta_ckpt, framework, dispositivo=dispositivo)

    # Dataloaders
    _, _, loader_isic, loader_ph2 = crear_dataloaders(config)

    dir_tablas = Path(config['rutas']['tablas'])
    dir_tablas.mkdir(parents=True, exist_ok=True)

    # Evaluar ISIC 2018
    print("\n" + "="*60)
    print("  Evaluación ISIC 2018 (Test interno)")
    print("="*60)
    res_isic = evaluar_dataset(
        framework, loader_isic, config, dispositivo,
        nombre="ISIC 2018", guardar_pred=True
    )

    # Evaluar PH2
    print("\n" + "="*60)
    print("  Evaluación PH2 (Test externo — dominio shift)")
    print("="*60)
    res_ph2 = evaluar_dataset(
        framework, loader_ph2, config, dispositivo,
        nombre="PH2", guardar_pred=True
    )

    # Guardar resultados en CSV
    for nombre, res in [('table5_isic2018', res_isic), ('table6_ph2', res_ph2)]:
        filas = []
        for metrica, stats in res['resumen'].items():
            if metrica == 'valores':
                continue
            filas.append({
                'metrica': metrica,
                'media':   stats['media'],
                'mediana': stats['mediana'],
                'std':     stats['std']
            })
        df = pd.DataFrame(filas)
        df.to_csv(dir_tablas / f"{nombre}.csv", index=False)
        print(f"  ✓ {nombre}.csv guardado")

    # Guardar predicciones para figuras
    import pickle
    dir_figs = Path(config['rutas']['figuras'])
    dir_figs.mkdir(parents=True, exist_ok=True)

    with open(dir_figs / 'predicciones_isic.pkl', 'wb') as f:
        pickle.dump(res_isic['predicciones'], f)
    with open(dir_figs / 'predicciones_ph2.pkl', 'wb') as f:
        pickle.dump(res_ph2['predicciones'], f)

    print(f"\n  ✓ Predicciones guardadas para generación de figuras")
    print(f"  ✓ Evaluación completa finalizada")

    return res_isic, res_ph2


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluar MBS-Framework')
    parser.add_argument('--config',     type=str, default='config.yaml')
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()
    evaluar_completo(args.config, args.checkpoint)
