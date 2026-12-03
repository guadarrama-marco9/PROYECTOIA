"""Configuracion general del sistema de logistica."""
import os
import numpy as np
import torch

TOTAL_ENVIOS = 1_000_000
SEMILLA = 42
EJECUTAR_CNN = True  # False para trabajar solo con actividades 1, 2 y 3

VARIABLES = ["distancia_km", "peso_kg", "trafico",
             "preparacion_horas", "paquetes"]


def inicializar():
    print("=" * 65)
    print("SISTEMA INTELIGENTE DE LOGISTICA")
    print("LOGISTICA MEXICANA S.A. DE C.V.")
    print("=" * 65)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    for carpeta in ("datos", "modelos", "resultados"):
        os.makedirs(carpeta, exist_ok=True)
