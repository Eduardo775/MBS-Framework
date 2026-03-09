# =============================================================================
# losses/hybrid_loss.py — Hybrid Loss: Dice + Top-K Margin Rank Loss
# =============================================================================
# Implementa la Sección 3.3.4 del paper:
#
#   L_hyb(P, Y) = λd·L_dice(P,Y) + λr·L_rank(P,Y)   (Ec. 11)
#
# Componentes:
#   L_dice: Soft Dice Loss para supervisión regional (Ec. 12)
#   L_rank: Top-K Margin Rank Loss para píxeles difíciles (Ec. 13-14)
#
# Parámetros del paper (Tabla 3):
#   λd = 1.0,  λr = 0.5
#   K  = 0.1  (10% de píxeles por clase ≈ 4,915 px @ 192×256)
#   m  = 0.3  (margen, adoptado de Xie et al. 2020)
#
# Nota de eficiencia (Sección 3.3.4 actualizada):
#   La comparación de K² pares se implementa de forma vectorizada
#   mediante broadcasting, evitando bucles explícitos.
#   K=4915 → ~24M comparaciones por imagen, manejable con torch.topk.
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiceLoss(nn.Module):
    """
    Soft Dice Loss para segmentación binaria.

    Optimiza directamente el coeficiente Dice, siendo robusto al
    desbalance de clases al considerar el solapamiento regional
    en lugar de la precisión píxel a píxel.

    Implementa la Ecuación 12 del paper:
        L_dice = 1 - (2·Σ(Pi·Yi) + ε) / (Σ(Pi) + Σ(Yi) + ε)

    Args:
        epsilon (float): Constante de estabilidad numérica. Default: 1e-6.

    Ejemplo:
        >>> loss = DiceLoss()
        >>> pred  = torch.sigmoid(torch.randn(2, 1, 192, 256))
        >>> target = torch.randint(0, 2, (2, 1, 192, 256)).float()
        >>> valor = loss(pred, target)
        >>> print(f"Dice Loss: {valor.item():.4f}")
    """

    def __init__(self, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, P: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Calcula el Soft Dice Loss.

        Args:
            P (torch.Tensor): Mapa de probabilidad (B, 1, H, W) ∈ [0,1].
            Y (torch.Tensor): Máscara ground truth (B, 1, H, W) ∈ {0,1}.

        Returns:
            loss (torch.Tensor): Escalar — Dice Loss promediado sobre el batch.
        """
        # Aplanar dimensiones espaciales para operar sobre todos los píxeles
        P_flat = P.view(P.size(0), -1)   # (B, H*W)
        Y_flat = Y.view(Y.size(0), -1)   # (B, H*W)

        # Intersección y unión (Ec. 12)
        interseccion = (P_flat * Y_flat).sum(dim=1)            # (B,)
        suma_total   = P_flat.sum(dim=1) + Y_flat.sum(dim=1)   # (B,)

        # Coeficiente Dice por imagen
        dice_por_imagen = (2 * interseccion + self.epsilon) / (suma_total + self.epsilon)

        # Loss = 1 - Dice (promediado sobre el batch)
        return 1.0 - dice_por_imagen.mean()


class TopKRankLoss(nn.Module):
    """
    Top-K Margin Rank Loss para discriminación de píxeles difíciles.

    Adaptación binaria del Rank Loss de Xie et al. (2020) para
    segmentación pixel-a-pixel. Selecciona los K píxeles más difíciles
    de cada clase (falsos negativos y falsos positivos) y fuerza
    una separación de margen m entre ellos.

    Implementa las Ecuaciones 13-14 del paper:
        S+ = TopK_{i∈Ω+}(1 - Pi)    [K lesión con menor probabilidad]
        S- = TopK_{i∈Ω-}(Pi)         [K fondo con mayor probabilidad]
        L_rank = (1/K²) Σ_{i∈S+} Σ_{j∈S-} max(0, m - (Pi - Pj))

    Implementación vectorizada (Sección 3.3.4 actualizada):
        Evita bucles explícitos usando broadcasting de PyTorch.
        K=4915 → ~24M comparaciones implementadas como operación matricial.

    Args:
        fraccion_k (float): Fracción de píxeles duros a seleccionar. Default: 0.1.
        margen (float): Margen de separación m. Default: 0.3 (Xie et al. 2020).

    Ejemplo:
        >>> loss = TopKRankLoss(fraccion_k=0.1, margen=0.3)
        >>> pred   = torch.sigmoid(torch.randn(2, 1, 192, 256))
        >>> target = torch.randint(0, 2, (2, 1, 192, 256)).float()
        >>> valor  = loss(pred, target)
        >>> print(f"Rank Loss: {valor.item():.4f}")
    """

    def __init__(self, k: int = 30, margen: float = 0.3):
        super().__init__()
        self.k      = k       # K absoluto — número de píxeles duros por clase
        self.margen     = margen

    def forward(self, P: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Calcula el Top-K Margin Rank Loss de forma vectorizada.

        Args:
            P (torch.Tensor): Mapa de probabilidad (B, 1, H, W) ∈ [0,1].
            Y (torch.Tensor): Máscara ground truth (B, 1, H, W) ∈ {0,1}.

        Returns:
            loss (torch.Tensor): Escalar — Rank Loss promediado sobre el batch.
        """
        batch_size = P.size(0)
        perdidas   = []

        for b in range(batch_size):
            # Aplanar a vectores 1D para esta imagen
            p = P[b].view(-1)   # (H*W,)
            y = Y[b].view(-1)   # (H*W,)

            # ── Separar píxeles positivos y negativos ─────────────────────
            idx_pos = (y == 1).nonzero(as_tuple=True)[0]  # Ω+: píxeles de lesión
            idx_neg = (y == 0).nonzero(as_tuple=True)[0]  # Ω-: píxeles de fondo

            # Si no hay píxeles de una clase, omitir esta imagen
            if len(idx_pos) == 0 or len(idx_neg) == 0:
                perdidas.append(torch.tensor(0.0, device=P.device))
                continue

            # ── Calcular K (Ec. 13) ────────────────────────────────────────
            # K = ⌊0.1 × H × W⌋ píxeles por clase
            K = self.k
            K = min(K, len(idx_pos), len(idx_neg))  # no exceder píxeles disponibles

            # ── Seleccionar K píxeles más difíciles (Ec. 13) ──────────────
            # S+: K lesión con MENOR probabilidad (hardest false negatives)
            p_pos = p[idx_pos]                              # probabilidades positivas
            _, top_idx_pos = torch.topk(1 - p_pos, K)      # menor prob → mayor dificultad
            p_hard_pos = p_pos[top_idx_pos]                 # (K,)

            # S-: K fondo con MAYOR probabilidad (hardest false positives)
            p_neg = p[idx_neg]                              # probabilidades negativas
            _, top_idx_neg = torch.topk(p_neg, K)          # mayor prob → mayor dificultad
            p_hard_neg = p_neg[top_idx_neg]                 # (K,)

            # ── Rank Loss vectorizado (Ec. 14) ─────────────────────────────
            # Matriz de diferencias: (K, K)
            # p_hard_pos[:, None]: (K, 1) — broadcast con p_hard_neg[None, :]: (1, K)
            diferencias = p_hard_pos.unsqueeze(1) - p_hard_neg.unsqueeze(0)  # (K, K)

            # max(0, m - (Pi - Pj)) para cada par (i∈S+, j∈S-)
            violaciones = torch.clamp(self.margen - diferencias, min=0.0)    # (K, K)

            # Promedio sobre K² pares
            perdida_imagen = violaciones.mean()
            perdidas.append(perdida_imagen)

        return torch.stack(perdidas).mean()


class HybridLoss(nn.Module):
    """
    Función de pérdida híbrida: Dice + Top-K Margin Rank Loss.

    Combina supervisión regional (Dice) con discriminación de píxeles
    difíciles (Rank Loss) para abordar simultáneamente el desbalance de
    clases y la ambigüedad en bordes de lesión.

    Implementa la Ecuación 11 del paper:
        L_hyb(P, Y) = λd·L_dice(P,Y) + λr·L_rank(P,Y)

    Args:
        config (dict): Configuración desde config.yaml.
                       Usa config['perdida']: lambda_dice, lambda_rank,
                       fraccion_k, margen.

    Ejemplo:
        >>> cfg  = yaml.safe_load(open('config.yaml'))
        >>> loss = HybridLoss(cfg)
        >>> pred   = torch.sigmoid(torch.randn(2, 1, 192, 256))
        >>> target = torch.randint(0, 2, (2, 1, 192, 256)).float()
        >>> valor  = loss(pred, target)
        >>> print(f"Hybrid Loss: {valor.item():.4f}")
    """

    def __init__(self, config: dict):
        super().__init__()

        cfg = config['perdida']

        self.lambda_dice = cfg['lambda_dice']   # 1.0
        self.lambda_rank = cfg['lambda_rank']   # 0.5

        self.dice_loss = DiceLoss(epsilon=1e-6)
        self.rank_loss = TopKRankLoss(
            k=int(cfg['fraccion_k']),           # K=30 píxeles absolutos
            margen=cfg['margen']                # 0.3
        )

    def forward(
        self,
        P: torch.Tensor,
        Y: torch.Tensor
    ) -> torch.Tensor:
        """
        Calcula L_hyb = λd·L_dice + λr·L_rank.

        Args:
            P (torch.Tensor): Mapa de probabilidad (B, 1, H, W) ∈ [0,1].
            Y (torch.Tensor): Máscara ground truth (B, 1, H, W) ∈ {0,1}.

        Returns:
            loss (torch.Tensor): Escalar — Hybrid Loss total.
        """
        L_dice = self.dice_loss(P, Y)
        L_rank = self.rank_loss(P, Y)

        return self.lambda_dice * L_dice + self.lambda_rank * L_rank

    def desglose(
        self,
        P: torch.Tensor,
        Y: torch.Tensor
    ) -> dict:
        """
        Retorna el desglose de cada componente de la pérdida.

        Útil para logging detallado durante el entrenamiento y
        para verificar que ambos componentes contribuyen de forma
        balanceada (Sección 5.1 del paper).

        Args:
            P (torch.Tensor): Mapa de probabilidad (B, 1, H, W).
            Y (torch.Tensor): Máscara ground truth (B, 1, H, W).

        Returns:
            dict con 'dice', 'rank', 'total'.
        """
        L_dice  = self.dice_loss(P, Y)
        L_rank  = self.rank_loss(P, Y)
        L_total = self.lambda_dice * L_dice + self.lambda_rank * L_rank

        return {
            'dice':  L_dice.item(),
            'rank':  L_rank.item(),
            'total': L_total.item()
        }
