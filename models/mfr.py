# =============================================================================
# models/mfr.py — Mutual Feature Reweighting (MFR) Module
# =============================================================================
# Implementa la Sección 3.3.3 del paper: "Mutual Feature Reweighting"
#
# Ecuaciones implementadas:
#   Ec. 7:  zc = GAP(Fc)              — Global Average Pooling
#   Ec. 8:  ω  = σ(W2 δ(W1 zc))      — SE-block con proyección C_c → C_e
#   Ec. 9:  F̂e = ω ⊗ Fe              — Recalibración channel-wise
#   Ec. 10: F̃e = F̂e + Fe = (ω+1)⊗Fe — Residual connection
#
# Decisión de diseño (resuelta en el paper, Sección 3.3.3 actualizada):
#   C_c = 256  (decoder Coarse-SN @ H/16×W/16)
#   C_e = 1024 (decoder Enhanced-SN @ H/16×W/16)
#   W2 proyecta de C_c/r → C_e (proyección cross-dimension en SE-block)
# =============================================================================

import torch
import torch.nn as nn
from typing import Tuple


class MFR(nn.Module):
    """
    Módulo de Repondeación Mutua de Features (Mutual Feature Reweighting).

    Establece un canal de comunicación bidireccional entre Coarse-SN y
    Enhanced-SN a nivel de features. El Coarse-SN actúa como proveedor
    de contexto: sus representaciones intermedias codifican la estructura
    global de la lesión, que es precisamente la información que Enhanced-SN
    necesita para evitar falsos positivos en regiones ricas en artefactos.

    La bidireccionalidad emerge durante la retropropagación: dado que ω
    es función diferenciable de Fc, el gradiente de L_ref se propaga hacia
    Coarse-SN a través de los pesos de atención (Sección 3.3.3, Fig. 6).

    Args:
        canales_coarse (int): C_c — dimensión de canales de Fc.
                              Valor: 256 (decoder DeepLabV3+ @ H/16×W/16).
        canales_enhanced (int): C_e — dimensión de canales de Fe.
                                Valor: 1024 (decoder Att.U-Net @ H/16×W/16).
        ratio_reduccion (int): r — factor de reducción del bottleneck SE.
                               Valor: 16 (convención SE-Net, Hu et al. 2018).

    Atributos:
        gap (nn.AdaptiveAvgPool2d): Global Average Pooling (Ec. 7).
        W1 (nn.Linear): Proyección C_c → C_c/r (bottleneck).
        W2 (nn.Linear): Proyección C_c/r → C_e (expansión cross-dimension).
        relu (nn.ReLU): Activación δ del bottleneck.
        sigmoid (nn.Sigmoid): Activación σ de salida (ω ∈ [0,1]^C_e).

    Ejemplo:
        >>> mfr = MFR(canales_coarse=256, canales_enhanced=1024, ratio_reduccion=16)
        >>> Fc = torch.randn(2, 256, 12, 16)   # Coarse-SN decoder @ H/16×W/16
        >>> Fe = torch.randn(2, 1024, 12, 16)  # Enhanced-SN decoder @ H/16×W/16
        >>> Fe_recalibrado = mfr(Fc, Fe)
        >>> print(Fe_recalibrado.shape)  # (2, 1024, 12, 16)
    """

    def __init__(
        self,
        canales_coarse:   int = 256,
        canales_enhanced: int = 1024,
        ratio_reduccion:  int = 16
    ):
        super().__init__()

        self.canales_coarse   = canales_coarse    # C_c = 256
        self.canales_enhanced = canales_enhanced  # C_e = 1024
        self.ratio_reduccion  = ratio_reduccion   # r   = 16

        # Dimensión del bottleneck
        dim_bottleneck = canales_coarse // ratio_reduccion  # 256/16 = 16

        # ── Paso 1: Global Average Pooling (Ec. 7) ───────────────────────────
        # GAP(Fc) → zc ∈ R^C_c
        self.gap = nn.AdaptiveAvgPool2d(1)

        # ── Paso 2: SE-block con proyección cross-dimension (Ec. 8) ──────────
        # W1: C_c → C_c/r  (compresión al bottleneck)
        self.W1 = nn.Linear(canales_coarse, dim_bottleneck, bias=False)

        # W2: C_c/r → C_e  (expansión al espacio de Fe — proyección cross-dim)
        # Nota: a diferencia del SE-block estándar donde W2: C/r → C,
        # aquí W2 proyecta al espacio de canales de Fe (C_e ≠ C_c).
        # Esto está documentado en la Sección 3.3.3 del paper actualizado.
        self.W2 = nn.Linear(dim_bottleneck, canales_enhanced, bias=False)

        # Activaciones
        self.relu    = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # Inicialización de pesos
        self._inicializar_pesos()

    def _inicializar_pesos(self):
        """
        Inicializa W1 y W2 con inicialización de Kaiming.

        Siguiendo la práctica estándar para capas lineales en redes
        con activación ReLU. W2 se inicializa con ganancia más pequeña
        para estabilidad en etapas iniciales del entrenamiento
        (cuando ω ≈ 0, el módulo degrada a identidad por el residual).
        """
        nn.init.kaiming_normal_(self.W1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.W2.weight, mode='fan_out', nonlinearity='sigmoid')

    def forward(
        self,
        Fc: torch.Tensor,
        Fe: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass del módulo MFR.

        Calcula pesos de atención channel-wise ω desde Fc y los aplica
        para recalibrar Fe, con conexión residual para preservar información
        original y estabilizar el gradiente en etapas tempranas.

        Args:
            Fc (torch.Tensor): Features del decoder Coarse-SN.
                               Forma: (B, C_c, H/16, W/16) = (B, 256, 12, 16).
            Fe (torch.Tensor): Features del decoder Enhanced-SN.
                               Forma: (B, C_e, H/16, W/16) = (B, 1024, 12, 16).

        Returns:
            Fe_tilde (torch.Tensor): Features recalibradas de Enhanced-SN.
                                     Forma: (B, C_e, H/16, W/16).
                                     Ec. 10: F̃e = (ω + 1) ⊗ Fe.

        Notas:
            - Cuando ω ≈ 0 (inicio del entrenamiento), F̃e ≈ Fe (identidad).
            - Los gradientes de L_ref fluyen hacia Coarse-SN a través de ω,
              implementando el efecto de bootstrapping mutuo.
        """
        B = Fc.size(0)

        # ── Paso 1: Global Average Pooling sobre Fc (Ec. 7) ──────────────────
        # Fc: (B, C_c, H/16, W/16) → zc: (B, C_c, 1, 1) → (B, C_c)
        zc = self.gap(Fc)           # (B, C_c, 1, 1)
        zc = zc.view(B, -1)         # (B, C_c) = (B, 256)

        # ── Paso 2: Generación de pesos de atención (Ec. 8) ──────────────────
        # W1: (B, C_c) → (B, C_c/r) = (B, 16)
        z_bottleneck = self.relu(self.W1(zc))

        # W2: (B, C_c/r) → (B, C_e) = (B, 1024)
        # Proyección cross-dimension: del espacio de Fc al espacio de Fe
        omega = self.sigmoid(self.W2(z_bottleneck))  # (B, C_e) = (B, 1024)

        # ── Paso 3: Recalibración de Fe con conexión residual (Ec. 9-10) ─────
        # Expandir omega para multiplicación broadcast: (B, C_e) → (B, C_e, 1, 1)
        omega = omega.view(B, self.canales_enhanced, 1, 1)

        # Ec. 9: F̂e = ω ⊗ Fe  (recalibración channel-wise)
        Fe_hat = omega * Fe          # (B, C_e, H/16, W/16)

        # Ec. 10: F̃e = F̂e + Fe = (ω + 1) ⊗ Fe  (residual)
        # Cuando ω ≈ 0 → F̃e ≈ Fe (identidad, sin pérdida de información)
        Fe_tilde = Fe_hat + Fe       # (B, C_e, H/16, W/16)

        return Fe_tilde

    def obtener_pesos_atencion(self, Fc: torch.Tensor) -> torch.Tensor:
        """
        Extrae los pesos de atención ω sin aplicar recalibración.

        Usado exclusivamente para visualización (Figure 7 del paper):
        análisis de la distribución de pesos por canal y generación
        de mapas de saliencia del módulo MFR.

        Args:
            Fc (torch.Tensor): Features del decoder Coarse-SN (B, C_c, H/16, W/16).

        Returns:
            omega (torch.Tensor): Pesos de atención (B, C_e) ∈ [0,1]^C_e.
                                  Valores > 0.7: canales amplificados (rojo en Fig. 7).
                                  Valores < 0.3: canales suprimidos (azul en Fig. 7).
        """
        B = Fc.size(0)
        zc           = self.gap(Fc).view(B, -1)
        z_bottleneck = self.relu(self.W1(zc))
        omega        = self.sigmoid(self.W2(z_bottleneck))  # (B, C_e)
        return omega
