# =============================================================================
# models/enhanced_sn.py — Enhanced Segmentation Network (Enhanced-SN)
# =============================================================================
# Implementa la Sección 3.3.2 del paper:
#   Attention U-Net con encoder ResNet-50 y entrada de 4 canales.
#
# Características:
#   - Entrada: I ⊕ Mc (imagen 3ch + máscara coarse 1ch = 4 canales, Ec. 4)
#   - Encoder: ResNet-50 con Conv1 modificada (RGB init + canal máscara random)
#   - Decoder: Attention U-Net con 3 Attention Gates (AG1-AG3, Ec. 5)
#   - MFR: señal aplicada entre primer upsample y AG1 @ H/16×W/16
#   - Salida: Pr — mapa de probabilidad refinado (B, 1, H, W)
#
# Fe se extrae ANTES de AG1, a resolución H/16×W/16 con 1024 canales.
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import torchvision.models as tv_models


class BloqueConvolucion(nn.Module):
    """
    Bloque convolucional estándar: Conv3x3 + BN + ReLU (×2).

    Usado en cada etapa del decoder de Attention U-Net.

    Args:
        canales_entrada (int): Número de canales de entrada.
        canales_salida (int): Número de canales de salida.
    """

    def __init__(self, canales_entrada: int, canales_salida: int):
        super().__init__()
        self.bloque = nn.Sequential(
            nn.Conv2d(canales_entrada, canales_salida, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(canales_salida),
            nn.ReLU(inplace=True),
            nn.Conv2d(canales_salida, canales_salida, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(canales_salida),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bloque(x)


class AttentionGate(nn.Module):
    """
    Attention Gate para filtrado selectivo de skip connections.

    Implementa la Ecuación 5 del paper:
        αi = σ2(ψᵀ(σ1(Wx·xl_i + Wg·gi + bg)) + bψ)

    El mapa de atención αi suprime artefactos dermoscópicos y enfoca
    la capacidad representacional en bordes de lesión ambiguos.

    Args:
        canales_skip (int): Canales de las skip connections del encoder (xl).
        canales_gating (int): Canales de la señal gating del decoder (g).
        canales_inter (int): Canales intermedios para el cálculo de atención.

    Ejemplo:
        >>> ag = AttentionGate(canales_skip=256, canales_gating=512, canales_inter=128)
        >>> skip = torch.randn(2, 256, 48, 64)
        >>> gating = torch.randn(2, 512, 24, 32)
        >>> skip_filtrado, alpha = ag(skip, gating)
        >>> print(skip_filtrado.shape)  # (2, 256, 48, 64)
        >>> print(alpha.shape)          # (2, 1, 48, 64)
    """

    def __init__(
        self,
        canales_skip:    int,
        canales_gating:  int,
        canales_inter:   int
    ):
        super().__init__()

        # Wx: proyección de skip connection
        self.Wx = nn.Conv2d(canales_skip, canales_inter, kernel_size=1, bias=False)

        # Wg: proyección de señal gating
        self.Wg = nn.Conv2d(canales_gating, canales_inter, kernel_size=1, bias=True)

        # ψ: proyección a mapa de atención 1D
        self.psi = nn.Conv2d(canales_inter, 1, kernel_size=1, bias=True)

        self.relu    = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.bn      = nn.BatchNorm2d(1)

    def forward(
        self,
        xl: torch.Tensor,
        g:  torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calcula skip connection filtrada por atención.

        Args:
            xl (torch.Tensor): Skip connection del encoder (B, C_skip, H, W).
            g  (torch.Tensor): Señal gating del decoder   (B, C_gate, H/2, W/2).

        Returns:
            xl_filtrado (torch.Tensor): Skip connection ponderada (B, C_skip, H, W).
            alpha (torch.Tensor): Mapa de atención (B, 1, H, W) ∈ [0,1].
        """
        # Proyectar skip connection y gating al espacio intermedio
        xl_proj = self.Wx(xl)                            # (B, C_inter, H, W)
        g_proj  = self.Wg(g)                             # (B, C_inter, H/2, W/2)

        # Upsample gating para alinear resolución con skip
        g_proj = F.interpolate(
            g_proj,
            size=xl_proj.shape[2:],
            mode='bilinear',
            align_corners=False
        )                                                # (B, C_inter, H, W)

        # Combinación y cálculo de coeficiente de atención (Ec. 5)
        combinado = self.relu(xl_proj + g_proj)          # σ1(Wx·xl + Wg·g)
        alpha     = self.sigmoid(self.bn(self.psi(combinado)))  # σ2(ψᵀ·...)

        # Filtrar skip connection: x̂l = αi ⊙ xl
        xl_filtrado = alpha * xl

        return xl_filtrado, alpha


class EnhancedSN(nn.Module):
    """
    Red de Segmentación Refinada basada en Attention U-Net con encoder ResNet-50.

    Recibe una entrada de 4 canales (I ⊕ Mc) y la señal de recalibración
    MFR para producir un mapa de probabilidad refinado Pr con alta
    precisión en bordes de lesión.

    Arquitectura (Figura 5 del paper):
        Encoder: ResNet-50 modificado (Conv1: 3ch → 4ch)
        Decoder: Attention U-Net con AG1, AG2, AG3
        MFR: señal aplicada entre Upsample y AG1 @ H/16×W/16

    Args:
        config (dict): Configuración desde config.yaml.

    Ejemplo:
        >>> cfg = yaml.safe_load(open('config.yaml'))
        >>> enhanced = EnhancedSN(cfg).cuda()
        >>> I_aug = torch.randn(2, 4, 192, 256).cuda()
        >>> Fc_prima = torch.randn(2, 1024, 12, 16).cuda()
        >>> Pr, Fe = enhanced(I_aug, Fc_prima)
        >>> print(Pr.shape)  # (2, 1, 192, 256)
        >>> print(Fe.shape)  # (2, 1024, 12, 16)
    """

    def __init__(self, config: dict):
        super().__init__()

        cfg_arch = config['arquitectura']['enhanced_sn']

        # ── Encoder: ResNet-50 con Conv1 modificada ──────────────────────────
        resnet = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)

        # Modificar Conv1 para aceptar 4 canales (Sección 3.3.2 del paper)
        # RGB: inicializado con pesos ImageNet
        # Canal 4 (máscara): inicializado aleatoriamente y aprendido conjuntamente
        conv1_original = resnet.conv1           # (64, 3, 7, 7)
        conv1_nueva = nn.Conv2d(
            in_channels=4,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        # Copiar pesos RGB desde ImageNet
        with torch.no_grad():
            conv1_nueva.weight[:, :3, :, :] = conv1_original.weight
            # Canal 4 (máscara): inicialización kaiming aleatoria
            nn.init.kaiming_normal_(
                conv1_nueva.weight[:, 3:4, :, :],
                mode='fan_out',
                nonlinearity='relu'
            )

        resnet.conv1 = conv1_nueva

        # Extraer etapas del encoder ResNet-50
        self.encoder_conv1   = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder_maxpool = resnet.maxpool
        self.encoder_stage1  = resnet.layer1   # H/4  × W/4  × 256
        self.encoder_stage2  = resnet.layer2   # H/8  × W/8  × 512
        self.encoder_stage3  = resnet.layer3   # H/16 × W/16 × 1024
        self.encoder_stage4  = resnet.layer4   # H/32 × W/32 × 2048

        # ── Decoder: Attention U-Net ─────────────────────────────────────────
        # Etapa 1: H/32 → H/16 (Bottleneck → AG1)
        # Fe se extrae AQUÍ, entre upsample y AG1 (C_e = 1024)
        self.up1        = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.ag1        = AttentionGate(
            canales_skip=1024,    # Stage 3 skip
            canales_gating=2048,  # Bottleneck
            canales_inter=512
        )
        self.conv_dec1  = BloqueConvolucion(2048 + 1024, 512)

        # Etapa 2: H/16 → H/8
        self.up2        = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.ag2        = AttentionGate(
            canales_skip=512,   # Stage 2 skip
            canales_gating=512, # Salida conv_dec1
            canales_inter=256
        )
        self.conv_dec2  = BloqueConvolucion(512 + 512, 256)

        # Etapa 3: H/8 → H/4
        self.up3        = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.ag3        = AttentionGate(
            canales_skip=256,   # Stage 1 skip
            canales_gating=256, # Salida conv_dec2
            canales_inter=128
        )
        self.conv_dec3  = BloqueConvolucion(256 + 256, 128)

        # Etapa 4: H/4 → H (restaurar resolución completa)
        self.up4        = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)

        # Clasificador final: 1×1 Conv → logits → sigmoid
        self.clasificador = nn.Conv2d(128, 1, kernel_size=1)

    def forward(
        self,
        I_aug:   torch.Tensor,
        Fc_prima: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass de Enhanced-SN.

        Args:
            I_aug (torch.Tensor): Entrada 4 canales (B, 4, H, W).
                                  I_aug = Concat(I, sg(Mc)) — Ec. 4.
            Fc_prima (torch.Tensor, optional): Features recalibradas del MFR
                                               (B, 1024, H/16, W/16).
                                               Si None, no se aplica MFR.

        Returns:
            Pr (torch.Tensor): Mapa de probabilidad refinado (B, 1, H, W).
            Fe (torch.Tensor): Features del decoder @ H/16×W/16 (B, 1024, H/16, W/16).
                               Usadas por el módulo MFR en el primer paso del framework.
        """
        # ── Encoder ──────────────────────────────────────────────────────────
        x  = self.encoder_conv1(I_aug)       # (B, 64,   H/2,  W/2)
        x  = self.encoder_maxpool(x)         # (B, 64,   H/4,  W/4)
        s1 = self.encoder_stage1(x)          # (B, 256,  H/4,  W/4)  — skip 1
        s2 = self.encoder_stage2(s1)         # (B, 512,  H/8,  W/8)  — skip 2
        s3 = self.encoder_stage3(s2)         # (B, 1024, H/16, W/16) — skip 3
        s4 = self.encoder_stage4(s3)         # (B, 2048, H/32, W/32) — bottleneck

        # ── Decoder Etapa 1: H/32 → H/16 ────────────────────────────────────
        # Fe: features ANTES de AG1 @ H/16×W/16 (C_e = 1024)
        # Este es el punto de extracción definido en Sección 3.3.3 del paper
        up1 = self.up1(s4)                   # (B, 2048, H/16, W/16)

        # Extraer Fe (antes de aplicar MFR o AG1)
        Fe = s3                              # (B, 1024, H/16, W/16)

        # Aplicar señal MFR si está disponible (F̃e reemplaza a Fe en AG1)
        skip3_para_ag1 = Fc_prima if Fc_prima is not None else Fe

        # AG1: filtrar skip connection de Stage 3 con señal gating del bottleneck
        skip3_filtrado, self.alpha_ag1 = self.ag1(skip3_para_ag1, s4)

        # Concatenar + Conv block
        d1 = torch.cat([up1, skip3_filtrado], dim=1)  # (B, 2048+1024, H/16, W/16)
        d1 = self.conv_dec1(d1)                        # (B, 512, H/16, W/16)

        # ── Decoder Etapa 2: H/16 → H/8 ─────────────────────────────────────
        up2 = self.up2(d1)                             # (B, 512, H/8, W/8)
        skip2_filtrado, self.alpha_ag2 = self.ag2(s2, d1)
        d2 = torch.cat([up2, skip2_filtrado], dim=1)   # (B, 512+512, H/8, W/8)
        d2 = self.conv_dec2(d2)                        # (B, 256, H/8, W/8)

        # ── Decoder Etapa 3: H/8 → H/4 ──────────────────────────────────────
        up3 = self.up3(d2)                             # (B, 256, H/4, W/4)
        skip1_filtrado, self.alpha_ag3 = self.ag3(s1, d2)
        d3 = torch.cat([up3, skip1_filtrado], dim=1)   # (B, 256+256, H/4, W/4)
        d3 = self.conv_dec3(d3)                        # (B, 128, H/4, W/4)

        # ── Decoder Etapa 4: H/4 → H ────────────────────────────────────────
        d4 = self.up4(d3)                              # (B, 128, H, W)

        # Clasificador final (Ec. 6)
        logits = self.clasificador(d4)                 # (B, 1, H, W)
        Pr     = torch.sigmoid(logits)                 # (B, 1, H, W) ∈ [0,1]

        return Pr, Fe

    def obtener_fe(self, I_aug: torch.Tensor) -> torch.Tensor:
        """
        Extrae Fe (encoder stage3) sin ejecutar el decoder completo.
        Usado en framework.py para evitar el doble forward completo.

        Args:
            I_aug: Imagen aumentada (B, 4, H, W)

        Returns:
            Fe: (B, 1024, H/16, W/16)
        """
        x  = self.encoder_conv1(I_aug)
        x  = self.encoder_maxpool(x)
        s1 = self.encoder_stage1(x)
        s2 = self.encoder_stage2(s1)
        s3 = self.encoder_stage3(s2)
        return s3  # Fe = s3

    def obtener_mapas_atencion(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Retorna los mapas de atención de los Attention Gates después del forward.

        Usados para visualización en Figure 11 del paper.

        Returns:
            alpha_ag1 (torch.Tensor): Mapa AG1 @ H/16×W/16 (B, 1, H/16, W/16).
            alpha_ag2 (torch.Tensor): Mapa AG2 @ H/8×W/8   (B, 1, H/8,  W/8).
            alpha_ag3 (torch.Tensor): Mapa AG3 @ H/4×W/4   (B, 1, H/4,  W/4).
        """
        return self.alpha_ag1, self.alpha_ag2, self.alpha_ag3
