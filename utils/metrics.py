# =============================================================================
# utils/metrics.py — Métricas de evaluación para segmentación de lesiones
# =============================================================================
# Versión compatible con torch==2.2.2 en Kaggle:
#   - Sin numpy() — usa operaciones PyTorch puras
#   - Sin scipy para HD/ASD — implementación con torch.cdist
#   - scipy solo para test de Wilcoxon (Tabla 9) con datos ya convertidos
# =============================================================================

import torch
import numpy as np
from typing import Dict, List
from scipy import stats


def calcular_metricas_regionales(
    pred:   torch.Tensor,
    target: torch.Tensor,
    umbral: float = 0.5
) -> Dict[str, float]:
    """
    Calcula métricas basadas en región (Dice, IoU, Accuracy, Sensitivity, Specificity).
    Implementación 100% PyTorch — sin numpy.
    """
    pred_bin    = (pred >= umbral).float()
    pred_flat   = pred_bin.view(-1)
    target_flat = target.float().view(-1)

    eps = 1e-7
    TP  = (pred_flat * target_flat).sum().item()
    FP  = (pred_flat * (1 - target_flat)).sum().item()
    FN  = ((1 - pred_flat) * target_flat).sum().item()
    TN  = ((1 - pred_flat) * (1 - target_flat)).sum().item()

    return {
        'dice':        (2 * TP + eps) / (2 * TP + FP + FN + eps),
        'iou':         (TP + eps) / (TP + FP + FN + eps),
        'accuracy':    (TP + TN + eps) / (TP + TN + FP + FN + eps),
        'sensitivity': (TP + eps) / (TP + FN + eps),
        'specificity': (TN + eps) / (TN + FP + eps),
    }


def calcular_hausdorff(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Hausdorff Distance — implementación PyTorch pura con torch.cdist.
    Args:
        pred   (torch.Tensor): Máscara binaria (H, W).
        target (torch.Tensor): Máscara GT (H, W).
    """
    pred_pts   = pred.float().nonzero(as_tuple=False).float()
    target_pts = target.float().nonzero(as_tuple=False).float()

    if len(pred_pts) == 0 or len(target_pts) == 0:
        return 0.0

    # Calcular en chunks para evitar OOM con imágenes grandes
    chunk = 512
    max_d1, max_d2 = torch.tensor(0.0), torch.tensor(0.0)

    for i in range(0, len(pred_pts), chunk):
        d = torch.cdist(pred_pts[i:i+chunk], target_pts)
        max_d1 = torch.max(max_d1, d.min(dim=1).values.max())

    for i in range(0, len(target_pts), chunk):
        d = torch.cdist(target_pts[i:i+chunk], pred_pts)
        max_d2 = torch.max(max_d2, d.min(dim=1).values.max())

    return float(max(max_d1, max_d2))


def calcular_asd(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Average Surface Distance — implementación PyTorch pura.
    Args:
        pred   (torch.Tensor): Máscara binaria (H, W).
        target (torch.Tensor): Máscara GT (H, W).
    """
    pred_pts   = pred.float().nonzero(as_tuple=False).float()
    target_pts = target.float().nonzero(as_tuple=False).float()

    if len(pred_pts) == 0 or len(target_pts) == 0:
        return 0.0

    chunk = 512
    sum_d1, sum_d2 = 0.0, 0.0

    for i in range(0, len(pred_pts), chunk):
        d = torch.cdist(pred_pts[i:i+chunk], target_pts)
        sum_d1 += d.min(dim=1).values.sum().item()

    for i in range(0, len(target_pts), chunk):
        d = torch.cdist(target_pts[i:i+chunk], pred_pts)
        sum_d2 += d.min(dim=1).values.sum().item()

    return float((sum_d1 / len(pred_pts) + sum_d2 / len(target_pts)) / 2)


def calcular_todas_metricas(
    pred:   torch.Tensor,
    target: torch.Tensor,
    umbral: float = 0.5
) -> Dict[str, float]:
    """
    Calcula todas las métricas del paper (regionales + de borde).
    100% PyTorch — sin numpy.
    """
    metricas  = calcular_metricas_regionales(pred, target, umbral)
    pred_bin  = (pred >= umbral).float()

    hds, asds = [], []
    for b in range(pred.shape[0]):
        p = pred_bin[b, 0]
        t = target[b, 0].float()
        hds.append(calcular_hausdorff(p, t))
        asds.append(calcular_asd(p, t))

    metricas['hausdorff'] = float(sum(hds) / len(hds))
    metricas['asd']       = float(sum(asds) / len(asds))
    return metricas


class AcumuladorMetricas:
    """Acumula métricas a lo largo de un epoch completo."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.valores: Dict[str, List[float]] = {
            'dice': [], 'iou': [], 'accuracy': [],
            'sensitivity': [], 'specificity': [],
            'hausdorff': [], 'asd': []
        }

    def actualizar(self, metricas: Dict[str, float]):
        for key in self.valores:
            if key in metricas:
                self.valores[key].append(metricas[key])

    def actualizar_por_imagen(self, pred, target, umbral=0.5):
        B = pred.size(0)
        for b in range(B):
            m = calcular_todas_metricas(pred[b:b+1], target[b:b+1], umbral)
            self.actualizar(m)

    def resumen(self) -> Dict[str, Dict[str, float]]:
        resumen = {}
        for key, vals in self.valores.items():
            if not vals:
                continue
            arr = torch.tensor(vals)
            resumen[key] = {
                'media':   float(arr.mean()),
                'mediana': float(arr.median()),
                'std':     float(arr.std()),
                'min':     float(arr.min()),
                'max':     float(arr.max()),
                'valores': arr.numpy()
            }
        return resumen

    def imprimir_resumen(self, prefijo: str = ""):
        resumen = self.resumen()
        print(f"\n{prefijo}")
        print(f"  {'Métrica':<15} {'Media':>8} {'Std':>8}")
        for key, s in resumen.items():
            if key == 'valores':
                continue
            m = 100 if key in ['dice','iou','accuracy','sensitivity','specificity'] else 1
            u = '%' if m == 100 else 'px'
            print(f"  {key:<15} {s['media']*m:>7.2f}{u} ± {s['std']*m:>5.2f}")


def test_wilcoxon(valores_propuesto, valores_baseline, alpha=0.05):
    """Test de Wilcoxon signed-rank para Tabla 9."""
    estadistico, p_value = stats.wilcoxon(
        valores_propuesto, valores_baseline, alternative='two-sided'
    )
    return {
        'estadistico':       float(estadistico),
        'p_value':           float(p_value),
        'significativo':     bool(p_value < alpha),
        'mediana_propuesto': float(np.median(valores_propuesto)),
        'mediana_baseline':  float(np.median(valores_baseline))
    }
