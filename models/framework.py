# =============================================================================
# models/framework.py — MBS-Framework: Integración completa
# =============================================================================
# Integra Coarse-SN, Enhanced-SN y MFR en el pipeline completo del paper.
# Implementa los Algoritmos 1 (Training) y 2 (Inference) del paper.
#
# Flujo de entrenamiento (Algoritmo 1):
#   Stage 1: Pc, Mc, Fc ← Coarse-SN(I)
#   Stage 2: I_aug ← Concat(I, sg(Mc))          [stop-gradient en Mc]
#   Stage 3: F̃e ← MFR(Fc, Fe)                  [Fe del primer paso Enhanced-SN]
#   Stage 4: Pr, Fe ← Enhanced-SN(I_aug, F̃e)
#   Stage 5: L_coarse, L_ref, L_total
#   Stage 6: Backpropagation
#
# Flujo de inferencia (Algoritmo 2):
#   Step 1: Pc, Mc, Fc ← Coarse-SN(I)
#   Step 2: I_aug ← Concat(I, Mc)
#   Step 3: F̃e ← MFR(Fc, Fe_inicial)
#   Step 4: Pr ← Enhanced-SN(I_aug, F̃e)
# =============================================================================

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional

from models.coarse_sn   import CoarseSN
from models.enhanced_sn import EnhancedSN
from models.mfr         import MFR


class MBSFramework(nn.Module):
    """
    Framework de Bootstrapping Mutuo centrado en Segmentación (MBS-Framework).

    Implementa el framework completo descrito en la Sección 3.3 del paper,
    incluyendo el mecanismo de bootstrapping bidireccional a través del
    módulo MFR y la supervisión por etapas con Hybrid Loss.

    Args:
        config (dict): Configuración completa desde config.yaml.

    Atributos:
        coarse_sn  (CoarseSN):   Red de segmentación gruesa.
        enhanced_sn (EnhancedSN): Red de segmentación refinada.
        mfr        (MFR):        Módulo de repondeación mutua de features.

    Ejemplo — Entrenamiento:
        >>> cfg = yaml.safe_load(open('config.yaml'))
        >>> framework = MBSFramework(cfg).cuda()
        >>> imagenes = torch.randn(2, 3, 192, 256).cuda()
        >>> salidas = framework(imagenes, modo='train')
        >>> print(salidas['Pc'].shape)   # (2, 1, 192, 256)
        >>> print(salidas['Pr'].shape)   # (2, 1, 192, 256)

    Ejemplo — Inferencia:
        >>> salidas = framework(imagenes, modo='inference')
        >>> print(salidas['Pr'].shape)   # (2, 1, 192, 256)
    """

    def __init__(self, config: dict):
        super().__init__()

        self.config = config

        # ── Módulos principales ───────────────────────────────────────────────
        self.coarse_sn   = CoarseSN(config)
        self.enhanced_sn = EnhancedSN(config)
        self.mfr         = MFR(
            canales_coarse=config['arquitectura']['mfr']['canales_coarse'],
            canales_enhanced=config['arquitectura']['mfr']['canales_enhanced'],
            ratio_reduccion=config['arquitectura']['mfr']['ratio_reduccion']
        )

    def forward(
        self,
        I: torch.Tensor,
        modo: str = 'train'
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass del framework completo.

        Implementa el Algoritmo 1 (entrenamiento) o Algoritmo 2 (inferencia)
        del paper según el parámetro 'modo'.

        Args:
            I    (torch.Tensor): Imagen dermoscópica (B, 3, H, W).
            modo (str): 'train' o 'inference'.
                        En 'train' retorna Pc, Mc, Pr y features para ablation.
                        En 'inference' retorna solo Pr.

        Returns:
            dict con:
                'Pc'    : Mapa de probabilidad coarse (B, 1, H, W).
                'Mc'    : Máscara binaria coarse      (B, 1, H, W).
                'Pr'    : Mapa de probabilidad refinado (B, 1, H, W).
                'Fc'    : Features Coarse-SN @ H/16×W/16 (solo train).
                'Fe'    : Features Enhanced-SN @ H/16×W/16 (solo train).
                'omega' : Pesos de atención MFR (B, C_e) (solo train).
        """
        # ══════════════════════════════════════════════════════════════════════
        # Stage 1: Segmentación Gruesa
        # Algoritmo 1, línea 3: Pc, Mc, Fc ← fc(I)
        # ══════════════════════════════════════════════════════════════════════
        Pc, Mc, Fc = self.coarse_sn(I)

        # ══════════════════════════════════════════════════════════════════════
        # Stage 2: Preparar entrada aumentada con stop-gradient
        # Algoritmo 1, línea 4: I_aug ← Concat(I, sg(Mc))
        #
        # stop-gradient: Mc.detach() — el gradiente de L_ref NO fluye por Mc
        # hacia Coarse-SN. El flujo de gradiente hacia Coarse-SN ocurre
        # EXCLUSIVAMENTE a través de los pesos ω del MFR (Sección 6.2).
        # ══════════════════════════════════════════════════════════════════════
        if modo == 'train':
            # Durante entrenamiento: stop-gradient explícito en Mc
            Mc_detach = Mc.detach()
        else:
            # Durante inferencia: no hay backprop, detach es innecesario
            Mc_detach = Mc

        # Concatenar imagen + máscara coarse → entrada 4 canales (Ec. 4)
        I_aug = torch.cat([I, Mc_detach], dim=1)  # (B, 4, H, W)

        # ══════════════════════════════════════════════════════════════════════
        # Stage 3: Mutual Feature Reweighting
        # Algoritmo 1, línea 5: F'c, F'e ← g(Fc, Fe)
        #
        # Nota de implementación: Enhanced-SN necesita un primer forward
        # parcial para obtener Fe antes de aplicar MFR. Esto se maneja
        # pasando Fc_prima=None en el primer forward de Enhanced-SN,
        # que retorna Fe sin recalibración. Luego MFR computa F̃e y
        # Enhanced-SN produce la predicción final con F̃e.
        # ══════════════════════════════════════════════════════════════════════

        # Primer forward de Enhanced-SN: obtener Fe sin ejecutar decoder completo
        # obtener_fe() ejecuta solo el encoder hasta stage3 — sin gradientes
        # para no interferir con el segundo forward completo
        esn = self.enhanced_sn.module if hasattr(self.enhanced_sn, 'module') else self.enhanced_sn
        with torch.no_grad():
            Fe = esn.obtener_fe(I_aug).detach()

        # MFR: recalibrar Fe usando Fc del Coarse-SN
        Fe_tilde = self.mfr(Fc, Fe)  # F̃e = (ω + 1) ⊗ Fe

        # Obtener omega para logging/visualización
        mfr_module = self.mfr.module if hasattr(self.mfr, "module") else self.mfr
        omega = mfr_module.obtener_pesos_atencion(Fc)  # (B, C_e)

        # ══════════════════════════════════════════════════════════════════════
        # Stage 4: Refinamiento de Bordes
        # Algoritmo 1, línea 6: Pr, Fe ← fe(I_aug, F'c)
        # ══════════════════════════════════════════════════════════════════════
        Pr, Fe_final = self.enhanced_sn(I_aug, Fc_prima=Fe_tilde)

        # ══════════════════════════════════════════════════════════════════════
        # Retornar resultados según modo
        # ══════════════════════════════════════════════════════════════════════
        if modo == 'inference':
            return {'Pr': Pr, 'Pc': Pc, 'Mc': Mc}

        # Modo entrenamiento: retornar todo para cálculo de losses y logging
        return {
            'Pc':    Pc,           # Para L_coarse
            'Mc':    Mc,           # Para visualización
            'Pr':    Pr,           # Para L_ref
            'Fc':    Fc,           # Para logging/visualización
            'Fe':    Fe_final,     # Para logging/visualización
            'omega': omega         # Para Figure 7 y logging
        }

    def calcular_perdidas(
        self,
        salidas:    Dict[str, torch.Tensor],
        Y:          torch.Tensor,
        funcion_perdida,
        config:     dict
    ) -> Dict[str, torch.Tensor]:
        """
        Calcula L_coarse, L_ref y L_total (Ec. 15-16 del paper).

        Args:
            salidas (dict): Salidas del forward pass con 'Pc' y 'Pr'.
            Y (torch.Tensor): Máscara ground truth (B, 1, H, W) ∈ {0,1}.
            funcion_perdida: Instancia de HybridLoss.
            config (dict): Configuración para obtener alpha.

        Returns:
            dict con 'L_coarse', 'L_ref', 'L_total'.

        Stage 5 del Algoritmo 1:
            L_coarse ← L_hyb(Pc, Y)   — supervisa Coarse-SN
            L_ref    ← L_hyb(Pr, Y)   — supervisa Enhanced-SN
            L_total  ← L_coarse + L_ref
        """
        alpha = config['perdida']['alpha']  # 0.4

        # Ec. 15
        L_coarse = funcion_perdida(salidas['Pc'], Y)
        L_ref    = funcion_perdida(salidas['Pr'], Y)

        # Ec. 16: L_total = α·L_coarse + (1-α)·L_ref
        L_total = alpha * L_coarse + (1 - alpha) * L_ref

        return {
            'L_coarse': L_coarse,
            'L_ref':    L_ref,
            'L_total':  L_total
        }

    def configurar_multi_gpu(self):
        """
        Configura DataParallel para entrenamiento con T4 x2 en Kaggle.

        IMPORTANTE: CoarseSN NO se envuelve en DataParallel porque usa
        un forward hook para extraer Fc. DataParallel crea réplicas del
        módulo donde el hook no funciona correctamente.

        Solución: solo Enhanced-SN y MFR usan DataParallel.
        CoarseSN corre en GPU 0 — sigue aprovechando mixed precision
        y el batch completo se procesa en Enhanced-SN con ambas GPUs.
        """
        if torch.cuda.device_count() > 1:
            n_gpus = torch.cuda.device_count()
            print(f"  Usando {n_gpus} GPUs")
            print(f"  Coarse-SN:   GPU 0 (hook Fc incompatible con DataParallel)")
            print(f"  Enhanced-SN: DataParallel activado")
            print(f"  MFR:         DataParallel activado")
            # CoarseSN: sin DataParallel por compatibilidad con hook
            self.enhanced_sn = nn.DataParallel(self.enhanced_sn)
            self.mfr         = nn.DataParallel(self.mfr)
        else:
            print("  Usando 1 GPU")

    def contar_parametros(self) -> Dict[str, int]:
        """
        Cuenta los parámetros entrenables de cada módulo.

        Usado para generar la Tabla 4 del paper (Computational Complexity).

        Returns:
            dict con parámetros de coarse_sn, enhanced_sn, mfr y total.
        """
        def _contar(modulo):
            return sum(p.numel() for p in modulo.parameters() if p.requires_grad)

        params = {
            'coarse_sn':   _contar(self.coarse_sn),
            'enhanced_sn': _contar(self.enhanced_sn),
            'mfr':         _contar(self.mfr),
        }
        params['total'] = sum(params.values())
        return params
