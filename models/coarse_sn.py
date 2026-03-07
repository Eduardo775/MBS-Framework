# =============================================================================
# models/coarse_sn.py — Coarse Segmentation Network (Coarse-SN)
# =============================================================================
# DeepLabV3+ con backbone ResNet-50 (output_stride=16)
#
# Solución DataParallel:
#   El hook de Fc no funciona con DataParallel porque crea réplicas del módulo.
#   Solución: extraer Fc directamente desde el encoder (antes de DataParallel)
#   usando un forward parcial del decoder, sin hooks.
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Tuple


class CoarseSN(nn.Module):
    """
    Red de Segmentación Gruesa basada en DeepLabV3+ con ResNet-50.

    Args:
        config (dict): Configuración desde config.yaml.

    Ejemplo:
        >>> coarse = CoarseSN(cfg).cuda()
        >>> x = torch.randn(2, 3, 192, 256).cuda()
        >>> Pc, Mc, Fc = coarse(x)
        >>> print(Pc.shape)  # (2, 1, 192, 256)
        >>> print(Fc.shape)  # (2, 256, 12, 16)
    """

    def __init__(self, config: dict):
        super().__init__()

        cfg_arch    = config['arquitectura']['coarse_sn']
        self.umbral = config['preprocesamiento']['umbral_mascara']

        # DeepLabV3+ completo
        self.modelo = smp.DeepLabV3Plus(
            encoder_name=cfg_arch['backbone'],
            encoder_weights=cfg_arch['pesos'],
            in_channels=cfg_arch['canales_entrada'],
            classes=cfg_arch['clases'],
            encoder_output_stride=cfg_arch['output_stride']
        )

        # Registrar hook en block1 del decoder para capturar Fc
        # Nota: el hook se registra ANTES de DataParallel en framework.py
        self._fc          = None
        self._hook_handle = self.modelo.decoder.block2[2].register_forward_hook(
            self._hook_fc
        )

    def _hook_fc(self, module, input, output):
        """Hook que captura la salida de block1 del decoder."""
        self._fc = output

    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass de Coarse-SN.

        Args:
            x (torch.Tensor): Imagen (B, 3, H, W).

        Returns:
            Pc (torch.Tensor): Probabilidad (B, 1, H, W).
            Mc (torch.Tensor): Máscara binaria (B, 1, H, W).
            Fc (torch.Tensor): Features decoder (B, 256, H/16, W/16).
        """
        self._fc = None

        # Forward completo — hook captura Fc automáticamente
        logits = self.modelo(x)

        # Pc: sigmoid de logits (Ec. 1)
        Pc = torch.sigmoid(logits)

        # Mc: umbralización (Ec. 2)
        Mc = (Pc >= self.umbral).float()

        if self._fc is None:
            raise RuntimeError(
                "Hook de Fc no capturó features. "
                "CoarseSN debe usarse SIN DataParallel directo — "
                "ver framework.py para la solución correcta."
            )

        return Pc, Mc, self._fc

    def eliminar_hook(self):
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __del__(self):
        self.eliminar_hook()
