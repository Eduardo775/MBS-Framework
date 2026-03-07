# =============================================================================
# models/coarse_sn.py — Coarse Segmentation Network (Coarse-SN)
# =============================================================================
# Implementa la Sección 3.3.1 del paper:
#   DeepLabV3+ con backbone ResNet-50 (output_stride=16)
#
# Salidas:
#   - Pc: mapa de probabilidad (B, 1, H, W)  — Ec. 1
#   - Mc: máscara binaria     (B, 1, H, W)  — Ec. 2
#   - Fc: features del decoder @ H/16×W/16  — para módulo MFR
#
# Observación de implementación:
#   torchvision no expone features intermedias del decoder de DeepLabV3+.
#   Se usa segmentation_models_pytorch (smp) que sí expone el encoder,
#   y se registra un forward hook para capturar Fc del decoder.
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Tuple


class CoarseSN(nn.Module):
    """
    Red de Segmentación Gruesa basada en DeepLabV3+ con ResNet-50.

    Produce una localización global de la lesión de alta cobertura
    (high-recall) que sirve como prior espacial para Enhanced-SN.
    Ver Sección 3.3.1 del paper.

    Args:
        config (dict): Configuración desde config.yaml.
                       Usa config['arquitectura']['coarse_sn'] y
                       config['preprocesamiento']['umbral_mascara'].

    Atributos:
        modelo (smp.DeepLabV3Plus): Arquitectura DeepLabV3+ base.
        umbral (float): Umbral τ para binarizar Pc → Mc (Ec. 2).
        _fc (torch.Tensor | None): Features capturadas del decoder (hook).

    Ejemplo:
        >>> cfg = yaml.safe_load(open('config.yaml'))
        >>> coarse = CoarseSN(cfg).cuda()
        >>> x = torch.randn(2, 3, 192, 256).cuda()
        >>> Pc, Mc, Fc = coarse(x)
        >>> print(Pc.shape)  # (2, 1, 192, 256)
        >>> print(Mc.shape)  # (2, 1, 192, 256)
        >>> print(Fc.shape)  # (2, 256, 12, 16)
    """

    def __init__(self, config: dict):
        super().__init__()

        cfg_arch = config['arquitectura']['coarse_sn']
        self.umbral = config['preprocesamiento']['umbral_mascara']

        # ── DeepLabV3+ con ResNet-50 ─────────────────────────────────────────
        self.modelo = smp.DeepLabV3Plus(
            encoder_name=cfg_arch['backbone'],          # "resnet50"
            encoder_weights=cfg_arch['pesos'],          # "imagenet"
            in_channels=cfg_arch['canales_entrada'],    # 3
            classes=cfg_arch['clases'],                 # 1
            encoder_output_stride=cfg_arch['output_stride']  # 16
        )

        # ── Hook para capturar Fc del decoder @ H/16×W/16 ───────────────────
        # El decoder de DeepLabV3+ en smp tiene la estructura:
        #   decoder → aspp → block1 (feature fusion) → block2 (refinement)
        # Fc se extrae de block1 (salida del ASPP fusionada con low-level features)
        # que corresponde a la resolución H/16×W/16 con 256 canales.
        self._fc          = None
        self._hook_handle = None
        self._registrar_hook()

    def _registrar_hook(self):
        """
        Registra un forward hook en la capa del decoder que produce
        las features a resolución H/16×W/16 (256 canales).

        El hook captura la salida de block1 del decoder de DeepLabV3+,
        que corresponde al punto de extracción de Fc definido en la
        Sección 3.3.3 del paper.
        """
        def hook_fc(module, input, output):
            # Guardar features del decoder (B, 256, H/16, W/16)
            self._fc = output

        # En smp.DeepLabV3Plus, el decoder expone:
        # modelo.decoder.block1 → Conv3x3 después de fusión ASPP + low-level
        # Este es el punto semánticamente más rico del decoder (256 ch, H/16×W/16)
        self._hook_handle = self.modelo.decoder.block1.register_forward_hook(hook_fc)

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass de Coarse-SN.

        Calcula el mapa de probabilidad Pc, la máscara binaria Mc
        y las features intermedias Fc para el módulo MFR.

        Args:
            x (torch.Tensor): Imagen dermoscópica (B, 3, H, W).
                               Normalizada con media/std ImageNet.

        Returns:
            Pc (torch.Tensor): Mapa de probabilidad (B, 1, H, W) ∈ [0,1].
                               Ec. 1: Pc = σ(Zc).
            Mc (torch.Tensor): Máscara binaria (B, 1, H, W) ∈ {0,1}.
                               Ec. 2: Mc = I(Pc ≥ τ).
            Fc (torch.Tensor): Features del decoder (B, 256, H/16, W/16).
                               Entrada al módulo MFR (Sección 3.3.3).
        """
        # Resetear features capturadas por el hook
        self._fc = None

        # Forward pass completo — el hook captura Fc automáticamente
        # modelo retorna logits (B, 1, H, W) sin sigmoid
        logits = self.modelo(x)

        # Pc: mapa de probabilidad con sigmoid (Ec. 1)
        Pc = torch.sigmoid(logits)

        # Mc: máscara binaria por umbralización (Ec. 2)
        # Se usa float para compatibilidad con concatenación posterior
        Mc = (Pc >= self.umbral).float()

        # Fc: features capturadas por el hook
        # Si el hook no capturó nada (no debería ocurrir), usar fallback
        if self._fc is None:
            raise RuntimeError(
                "El hook de Fc no capturó features. "
                "Verificar que self.modelo.decoder.block1 existe en smp."
            )

        Fc = self._fc  # (B, 256, H/16, W/16)

        return Pc, Mc, Fc

    def eliminar_hook(self):
        """
        Elimina el forward hook registrado.

        Llamar al finalizar el entrenamiento para liberar memoria.
        """
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __del__(self):
        """Limpieza automática del hook al destruir el objeto."""
        self.eliminar_hook()
