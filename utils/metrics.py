# =============================================================================
# utils/metrics.py — Métricas de evaluación para segmentación de lesiones
# =============================================================================
# Implementa las métricas de la Sección 4.3 del paper:
#
# Métricas regionales (Sección 4.3.1):
#   - Dice Coefficient
#   - Jaccard Index (IoU)
#   - Accuracy
#   - Sensitivity (Recall)
#   - Specificity
#
# Métricas de borde (Sección 4.3.2):
#   - Hausdorff Distance (HD)
#   - Average Surface Distance (ASD)
#
# Test estadístico (Sección 5.6):
#   - Wilcoxon signed-rank test (Tabla 9)
# =============================================================================

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from scipy.spatial.distance import directed_hausdorff
from scipy import stats


def calcular_metricas_regionales(
    pred:   torch.Tensor,
    target: torch.Tensor,
    umbral: float = 0.5
) -> Dict[str, float]:
    """
    Calcula métricas basadas en región (Sección 4.3.1 del paper).

    Convierte predicciones continuas a binarias mediante umbralización
    y computa las métricas estándar de segmentación.

    Args:
        pred   (torch.Tensor): Mapa de probabilidad (B, 1, H, W) ∈ [0,1].
        target (torch.Tensor): Máscara GT (B, 1, H, W) ∈ {0,1}.
        umbral (float): Umbral para binarizar pred. Default: 0.5.

    Returns:
        dict con 'dice', 'iou', 'accuracy', 'sensitivity', 'specificity'.
        Todos los valores son flotantes en [0, 1].

    Ejemplo:
        >>> pred   = torch.sigmoid(torch.randn(4, 1, 192, 256))
        >>> target = torch.randint(0, 2, (4, 1, 192, 256)).float()
        >>> metricas = calcular_metricas_regionales(pred, target)
        >>> print(metricas)
    """
    # Binarizar predicción
    pred_bin = (pred >= umbral).float()

    # Aplanar para operaciones de conjunto
    pred_flat   = pred_bin.view(-1)
    target_flat = target.view(-1)

    # Componentes básicos
    TP = (pred_flat * target_flat).sum().item()
    FP = (pred_flat * (1 - target_flat)).sum().item()
    FN = ((1 - pred_flat) * target_flat).sum().item()
    TN = ((1 - pred_flat) * (1 - target_flat)).sum().item()

    eps = 1e-7  # Estabilidad numérica

    # ── Métricas (Sección 4.3.1) ──────────────────────────────────────────
    dice        = (2 * TP + eps) / (2 * TP + FP + FN + eps)
    iou         = (TP + eps) / (TP + FP + FN + eps)
    accuracy    = (TP + TN + eps) / (TP + TN + FP + FN + eps)
    sensitivity = (TP + eps) / (TP + FN + eps)   # Recall
    specificity = (TN + eps) / (TN + FP + eps)

    return {
        'dice':        dice,
        'iou':         iou,
        'accuracy':    accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity
    }


def calcular_hausdorff(
    pred:   np.ndarray,
    target: np.ndarray
) -> float:
    """
    Calcula la Distancia de Hausdorff entre contornos predichos y GT.

    HD = max(d(∂P, ∂G), d(∂G, ∂P))

    Sensible a outliers: mide la peor correspondencia entre contornos.
    Métricas bajas indican mejor alineación de bordes (↓ mejor).

    Args:
        pred   (np.ndarray): Máscara binaria predicha (H, W) ∈ {0,1}.
        target (np.ndarray): Máscara GT (H, W) ∈ {0,1}.

    Returns:
        float: Distancia de Hausdorff en píxeles. 0.0 si máscaras vacías.
    """
    # Extraer puntos de contorno
    pred_pts   = np.argwhere(pred > 0.5)
    target_pts = np.argwhere(target > 0.5)

    if len(pred_pts) == 0 or len(target_pts) == 0:
        return 0.0

    # Hausdorff bidireccional
    hd_forward  = directed_hausdorff(pred_pts, target_pts)[0]
    hd_backward = directed_hausdorff(target_pts, pred_pts)[0]

    return max(hd_forward, hd_backward)


def calcular_asd(
    pred:   np.ndarray,
    target: np.ndarray
) -> float:
    """
    Calcula la Distancia de Superficie Promedio (Average Surface Distance).

    ASD: distancia promedio entre todos los puntos de ambos contornos.
    Menos sensible a outliers que HD; mide precisión global de contorno.

    Args:
        pred   (np.ndarray): Máscara binaria predicha (H, W) ∈ {0,1}.
        target (np.ndarray): Máscara GT (H, W) ∈ {0,1}.

    Returns:
        float: ASD en píxeles. 0.0 si máscaras vacías.
    """
    from scipy.ndimage import distance_transform_edt

    pred_pts   = np.argwhere(pred > 0.5).astype(float)
    target_pts = np.argwhere(target > 0.5).astype(float)

    if len(pred_pts) == 0 or len(target_pts) == 0:
        return 0.0

    # Distancia promedio desde pred hacia target y viceversa
    dist_pred_to_target = np.min(
        np.linalg.norm(pred_pts[:, None] - target_pts[None, :], axis=2),
        axis=1
    ).mean()

    dist_target_to_pred = np.min(
        np.linalg.norm(target_pts[:, None] - pred_pts[None, :], axis=2),
        axis=1
    ).mean()

    return (dist_pred_to_target + dist_target_to_pred) / 2.0


def calcular_todas_metricas(
    pred:   torch.Tensor,
    target: torch.Tensor,
    umbral: float = 0.5
) -> Dict[str, float]:
    """
    Calcula todas las métricas del paper (regionales + de borde).

    Función principal de evaluación que computa el conjunto completo
    de métricas para una batch de predicciones.

    Args:
        pred   (torch.Tensor): Probabilidades (B, 1, H, W) ∈ [0,1].
        target (torch.Tensor): Máscaras GT (B, 1, H, W) ∈ {0,1}.
        umbral (float): Umbral de binarización. Default: 0.5.

    Returns:
        dict con todas las métricas: dice, iou, accuracy, sensitivity,
        specificity, hausdorff, asd.

    Ejemplo:
        >>> metricas = calcular_todas_metricas(pred, target)
        >>> print(f"Dice: {metricas['dice']:.4f}")
        >>> print(f"HD:   {metricas['hausdorff']:.2f} px")
    """
    # ── Métricas regionales ────────────────────────────────────────────────
    metricas = calcular_metricas_regionales(pred, target, umbral)

    # ── Métricas de borde (requieren numpy, por imagen) ───────────────────
    pred_np   = (pred.cpu().numpy() >= umbral).astype(np.uint8)
    target_np = target.cpu().numpy().astype(np.uint8)

    hds  = []
    asds = []

    for b in range(pred_np.shape[0]):
        p = pred_np[b, 0]    # (H, W)
        t = target_np[b, 0]  # (H, W)
        hds.append(calcular_hausdorff(p, t))
        asds.append(calcular_asd(p, t))

    metricas['hausdorff'] = float(np.mean(hds))
    metricas['asd']       = float(np.mean(asds))

    return metricas


class AcumuladorMetricas:
    """
    Acumula métricas a lo largo de un epoch completo.

    Mantiene listas de valores por imagen para calcular estadísticas
    (media, mediana, std) al final del epoch. Las distribuciones por
    imagen son necesarias para los boxplots (Figure 9) y el test
    de Wilcoxon (Tabla 9).

    Ejemplo:
        >>> acum = AcumuladorMetricas()
        >>> for pred, target in loader:
        ...     m = calcular_todas_metricas(pred, target)
        ...     acum.actualizar(m)
        >>> resumen = acum.resumen()
        >>> print(resumen['dice']['media'])
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reinicia todos los acumuladores."""
        self.valores: Dict[str, List[float]] = {
            'dice':        [],
            'iou':         [],
            'accuracy':    [],
            'sensitivity': [],
            'specificity': [],
            'hausdorff':   [],
            'asd':         []
        }

    def actualizar(self, metricas: Dict[str, float]):
        """
        Agrega los valores de un batch al acumulador.

        Args:
            metricas (dict): Salida de calcular_todas_metricas().
        """
        for key in self.valores:
            if key in metricas:
                self.valores[key].append(metricas[key])

    def actualizar_por_imagen(
        self,
        pred:   torch.Tensor,
        target: torch.Tensor,
        umbral: float = 0.5
    ):
        """
        Calcula y acumula métricas imagen por imagen dentro de un batch.

        Necesario para obtener distribuciones correctas para Figure 9
        y Tabla 9 (una observación por imagen, no por batch).

        Args:
            pred   (torch.Tensor): (B, 1, H, W)
            target (torch.Tensor): (B, 1, H, W)
            umbral (float): Umbral de binarización.
        """
        B = pred.size(0)
        for b in range(B):
            m = calcular_todas_metricas(
                pred[b:b+1],
                target[b:b+1],
                umbral
            )
            self.actualizar(m)

    def resumen(self) -> Dict[str, Dict[str, float]]:
        """
        Calcula estadísticas descriptivas de todas las métricas acumuladas.

        Returns:
            dict anidado: metrica → {media, mediana, std, min, max}.
            Los valores de media se usan para Tablas 5, 6, 7, 8.
            Los valores de mediana se usan para Tabla 9 (Wilcoxon).
        """
        resumen = {}
        for key, vals in self.valores.items():
            if len(vals) == 0:
                continue
            arr = np.array(vals)
            resumen[key] = {
                'media':   float(np.mean(arr)),
                'mediana': float(np.median(arr)),
                'std':     float(np.std(arr)),
                'min':     float(np.min(arr)),
                'max':     float(np.max(arr)),
                'valores': arr   # Para boxplots (Figure 9) y Wilcoxon (Tabla 9)
            }
        return resumen

    def imprimir_resumen(self, prefijo: str = ""):
        """
        Imprime el resumen de métricas en formato legible.

        Args:
            prefijo (str): Prefijo para la línea (ej. "ISIC2018 Test").
        """
        resumen = self.resumen()
        print(f"\n{prefijo}")
        print(f"  {'Métrica':<15} {'Media':>8} {'Mediana':>8} {'Std':>8}")
        print(f"  {'-'*42}")
        for key, stats_val in resumen.items():
            if key == 'valores':
                continue
            multiplicador = 100 if key in ['dice','iou','accuracy','sensitivity','specificity'] else 1
            unidad = '%' if multiplicador == 100 else 'px'
            print(
                f"  {key:<15} "
                f"{stats_val['media']*multiplicador:>7.2f}{unidad} "
                f"{stats_val['mediana']*multiplicador:>7.2f}{unidad} "
                f"{stats_val['std']*multiplicador:>7.2f}"
            )


def test_wilcoxon(
    valores_propuesto: np.ndarray,
    valores_baseline:  np.ndarray,
    alpha:             float = 0.05
) -> Dict[str, float]:
    """
    Test de Wilcoxon signed-rank (pareado) entre framework propuesto y baseline.

    Implementa la Sección 5.6 del paper (Tabla 9):
        H0: no hay diferencia significativa entre propuesto y baseline
        H1: el propuesto es significativamente diferente

    Args:
        valores_propuesto (np.ndarray): Valores de métrica del modelo propuesto.
        valores_baseline  (np.ndarray): Valores de métrica del baseline.
        alpha (float): Nivel de significancia. Default: 0.05.

    Returns:
        dict con 'estadistico', 'p_value', 'significativo', 'mediana_propuesto',
        'mediana_baseline'.
    """
    estadistico, p_value = stats.wilcoxon(
        valores_propuesto,
        valores_baseline,
        alternative='two-sided'
    )

    return {
        'estadistico':        float(estadistico),
        'p_value':            float(p_value),
        'significativo':      bool(p_value < alpha),
        'mediana_propuesto':  float(np.median(valores_propuesto)),
        'mediana_baseline':   float(np.median(valores_baseline))
    }
