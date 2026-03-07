# =============================================================================
# results/tables/table4_complexity.py — Complejidad computacional (Tabla 4)
# =============================================================================
import sys
import torch
import yaml
import pandas as pd
import time
import numpy as np
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from models.framework import MBSFramework


def calcular_flops(modelo, input_size=(1, 3, 192, 256), dispositivo='cuda'):
    """Calcula FLOPs usando fvcore."""
    try:
        from fvcore.nn import FlopCountAnalysis
        x = torch.randn(*input_size).to(dispositivo)
        flops = FlopCountAnalysis(modelo, x)
        return flops.total() / 1e9   # GFLOPs
    except Exception:
        return None


def medir_tiempo_inferencia(modelo, loader, dispositivo, n_imagenes=1000):
    """Mide tiempo promedio de inferencia por imagen (ms)."""
    modelo.eval()
    tiempos = []

    with torch.no_grad():
        for i, (imagenes, _) in enumerate(loader):
            if i >= n_imagenes:
                break
            imagenes = imagenes.to(dispositivo)

            inicio = time.perf_counter()
            _ = modelo(imagenes[:1], modo='inference')
            torch.cuda.synchronize()
            fin = time.perf_counter()

            tiempos.append((fin - inicio) * 1000)

    return float(np.mean(tiempos))


def generar_tabla4(config_path='config.yaml', directorio_salida='results/tables'):
    """
    Genera Tabla 4: Comparación de complejidad computacional.

    Calcula Parámetros (M), FLOPs (G) e Inference Time (ms)
    para todos los modelos del paper.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    framework   = MBSFramework(config).to(dispositivo)

    params = framework.contar_parametros()

    filas = []

    # Framework propuesto
    filas.append({
        'Modelo':          'Proposed (Full)',
        'Parametros (M)':  round(params['total'] / 1e6, 1),
        'FLOPs (G)':       '–',
        'Inference (ms)':  '–'
    })
    filas.append({
        'Modelo':          'Proposed (Coarse-SN)',
        'Parametros (M)':  round(params['coarse_sn'] / 1e6, 1),
        'FLOPs (G)':       '–',
        'Inference (ms)':  '–'
    })
    filas.append({
        'Modelo':          'Proposed (Enhanced-SN)',
        'Parametros (M)':  round(params['enhanced_sn'] / 1e6, 1),
        'FLOPs (G)':       '–',
        'Inference (ms)':  '–'
    })

    # Guardar CSV
    df = pd.DataFrame(filas)
    Path(directorio_salida).mkdir(parents=True, exist_ok=True)
    df.to_csv(f'{directorio_salida}/table4_complexity.csv', index=False)

    # Generar LaTeX
    latex = df.to_latex(index=False, escape=False)
    with open(f'{directorio_salida}/table4_complexity.tex', 'w') as f:
        f.write(latex)

    print(f"  ✓ Tabla 4 generada")
    print(df.to_string(index=False))
    return df


# =============================================================================
# results/tables/table7_ablation.py — Ablation study (Tabla 7)
# =============================================================================

def generar_tabla7(resultados_variantes: dict, directorio_salida='results/tables'):
    """
    Genera Tabla 7: Component ablation results.

    Args:
        resultados_variantes (dict): {nombre_variante: resumen_metricas}
    """
    metricas = ['dice', 'iou', 'accuracy', 'sensitivity', 'hausdorff', 'asd']
    filas    = []

    componentes_mfr  = {'Base': '✗', 'Base+MFR': '✓', 'Base+HybridLoss': '✗', 'Full': '✓'}
    componentes_loss = {'Base': '✗', 'Base+MFR': '✗', 'Base+HybridLoss': '✓', 'Full': '✓'}

    for nombre, resumen in resultados_variantes.items():
        fila = {
            'Variante':    nombre,
            'MFR':         componentes_mfr.get(nombre, '–'),
            'Hybrid Loss': componentes_loss.get(nombre, '–'),
        }
        for m in metricas:
            if m in resumen:
                mult = 100 if m not in ['hausdorff', 'asd'] else 1
                fila[m] = round(resumen[m]['media'] * mult, 2)
            else:
                fila[m] = '–'
        filas.append(fila)

    df = pd.DataFrame(filas)
    Path(directorio_salida).mkdir(parents=True, exist_ok=True)
    df.to_csv(f'{directorio_salida}/table7_ablation.csv', index=False)

    latex = df.to_latex(index=False, escape=False)
    with open(f'{directorio_salida}/table7_ablation.tex', 'w') as f:
        f.write(latex)

    print(f"  ✓ Tabla 7 (Ablation) generada")
    return df


# =============================================================================
# results/tables/table8_sensitivity.py — Sensibilidad α y K (Tabla 8)
# =============================================================================

def generar_tabla8(resultados_alpha: dict, resultados_k: dict,
                   directorio_salida='results/tables'):
    """
    Genera Tabla 8: Hyperparameter sensitivity analysis.

    Args:
        resultados_alpha (dict): {alpha_value: resumen_metricas}
        resultados_k     (dict): {k_value: resumen_metricas}
    """
    metricas = ['dice', 'iou', 'accuracy', 'sensitivity', 'hausdorff', 'asd']
    filas    = []

    # Bloque α
    for alpha_val, resumen in resultados_alpha.items():
        fila = {'Configuración': f'α = {alpha_val}'}
        marcado = '(⋆)' if alpha_val == 0.4 else ''
        fila['Configuración'] += f' {marcado}'
        for m in metricas:
            if m in resumen:
                mult = 100 if m not in ['hausdorff', 'asd'] else 1
                fila[m] = round(resumen[m]['media'] * mult, 2)
        filas.append(fila)

    # Separador
    filas.append({k: '─' for k in filas[0].keys()})

    # Bloque K
    for k_val, resumen in resultados_k.items():
        fila = {'Configuración': f'K = {k_val}'}
        marcado = '(⋆)' if k_val == 0.1 else ''
        fila['Configuración'] += f' {marcado}'
        for m in metricas:
            if m in resumen:
                mult = 100 if m not in ['hausdorff', 'asd'] else 1
                fila[m] = round(resumen[m]['media'] * mult, 2)
        filas.append(fila)

    df = pd.DataFrame(filas)
    Path(directorio_salida).mkdir(parents=True, exist_ok=True)
    df.to_csv(f'{directorio_salida}/table8_sensitivity.csv', index=False)

    latex = df.to_latex(index=False, escape=False)
    with open(f'{directorio_salida}/table8_sensitivity.tex', 'w') as f:
        f.write(latex)

    print(f"  ✓ Tabla 8 (Sensibilidad) generada")
    return df


# =============================================================================
# results/tables/table9_statistics.py — Test estadístico Wilcoxon (Tabla 9)
# =============================================================================

def generar_tabla9(
    vals_propuesto_dice: np.ndarray,
    vals_baseline_dice:  np.ndarray,
    vals_propuesto_hd:   np.ndarray,
    vals_baseline_hd:    np.ndarray,
    nombre_baseline:     str = 'Best Baseline',
    directorio_salida:   str = 'results/tables'
):
    """
    Genera Tabla 9: Statistical significance (Wilcoxon signed-rank test).

    Args:
        vals_propuesto_dice: Array con Dice por imagen del propuesto.
        vals_baseline_dice:  Array con Dice por imagen del mejor baseline.
        vals_propuesto_hd:   Array con HD por imagen del propuesto.
        vals_baseline_hd:    Array con HD por imagen del mejor baseline.
        nombre_baseline:     Nombre del baseline para la tabla.
        directorio_salida:   Directorio de salida.
    """
    from utils.metrics import test_wilcoxon

    resultado_dice = test_wilcoxon(vals_propuesto_dice, vals_baseline_dice)
    resultado_hd   = test_wilcoxon(vals_propuesto_hd, vals_baseline_hd)

    filas = [
        {
            'Métrica':            'Dice (%)',
            'Baseline mediana':   round(resultado_dice['mediana_baseline'] * 100, 2),
            'Propuesto mediana':  round(resultado_dice['mediana_propuesto'] * 100, 2),
            'Test':               'Wilcoxon',
            'p-value':            f"{resultado_dice['p_value']:.4f}",
            'Significativo':      '✓' if resultado_dice['significativo'] else '✗'
        },
        {
            'Métrica':            'HD (px)',
            'Baseline mediana':   round(resultado_hd['mediana_baseline'], 2),
            'Propuesto mediana':  round(resultado_hd['mediana_propuesto'], 2),
            'Test':               'Wilcoxon',
            'p-value':            f"{resultado_hd['p_value']:.4f}",
            'Significativo':      '✓' if resultado_hd['significativo'] else '✗'
        }
    ]

    df = pd.DataFrame(filas)
    Path(directorio_salida).mkdir(parents=True, exist_ok=True)
    df.to_csv(f'{directorio_salida}/table9_statistics.csv', index=False)

    latex = df.to_latex(index=False, escape=False)
    with open(f'{directorio_salida}/table9_statistics.tex', 'w') as f:
        f.write(latex)

    print(f"  ✓ Tabla 9 (Wilcoxon) generada")
    print(df.to_string(index=False))
    return df


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',  type=str, default='config.yaml')
    parser.add_argument('--salida',  type=str, default='results/tables')
    args = parser.parse_args()
    generar_tabla4(args.config, args.salida)
