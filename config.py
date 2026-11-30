"""
Módulo de Configuración Global (config.py)
------------------------------------------
Centraliza todos los hiperparámetros financieros, el universo de activos,
las restricciones estructurales por clúster, las opiniones (views) del modelo
Black-Litterman y los parámetros de simulación del backtesting.
"""

import os

# =========================================================================
# 1. UNIVERSO DE INVERSIÓN Y REFERENCIA (BENCHMARK)
# =========================================================================
# Universo principal compuesto por 11 acciones tecnológicas de alta liquidez
TICKERS = [
    'INTC', 'NFLX', 'AMD', 'AMZN', 'NVDA',
    'META', 'QCOM', 'ORCL', 'MDB', 'GOOGL', 'MSFT'
]

# Agrupación estructural por clústeres sectoriales/estadísticos.
# Permite controlar la concentración de riesgo y evitar duplicar exposición
# en activos altamente correlacionados dentro de un mismo grupo.
CLUSTERS = {
    'Semis_Google': ['QCOM', 'AMD', 'INTC', 'GOOGL'],
    'MegaCap_Cloud': ['META', 'NFLX', 'NVDA', 'MSFT', 'AMZN', 'ORCL'],
    'Independiente': ['MDB']
}

# Activos descorrelacionados o defensivos (oro, bonos del Tesoro, consumo básico,
# servicios públicos) evaluados mediante la Portfolio Improvement Rule (PIR)
# para verificar si su inclusión mejora el Ratio de Sharpe de la cartera base.
CANDIDATOS_EXTERNOS = ['GLD', 'TLT', 'XLP', 'XLU']

# Índice de referencia (S&P 500 ETF) y fecha de inicio del histórico
BENCHMARK = 'SPY'
START_DATE = '2019-12-31'

# =========================================================================
# 2. PARÁMETROS FINANCIEROS Y TEÓRICOS (CAPM / LUEHRMAN)
# =========================================================================
RF_ANUAL = 0.04                 # Tasa libre de riesgo anualizada (4.0%)
RF_MENSUAL = RF_ANUAL / 12      # Equivalente mensual para optimización

EMRP_ANUAL = 0.055              # Prima de Riesgo de Mercado estructural (5.5% anual)
EMRP_MENSUAL = EMRP_ANUAL / 12  # Equivalente mensual para calibrar retornos de equilibrio

# =========================================================================
# 3. PARÁMETROS DEL MODELO BLACK-LITTERMAN (EQUILIBRIO Y OPINIONES)
# =========================================================================
# Pesos de equilibrio referenciales (prior):
# - Si es None, el optimizador asume una distribución equiponderada (1/N).
# - Puede definirse como un diccionario {'TICKER': peso} para reflejar capitalización.
BL_PESOS_EQUILIBRIO = None

# Matriz de opiniones subjetivas (Views) del gestor en retorno ANUAL esperado:
# - Opinión absoluta: {'TICKER': 1.0} -> El activo rendirá X% anual.
# - Opinión relativa: {'GANADOR': 1.0, 'PERDEDOR': -1.0} -> Diferencial esperado entre ambos.
BL_VIEWS = [
    {
        'descripcion': 'NVDA rendirá 18% anual',
        'activos': {'NVDA': 1.0},
        'retorno_anual': 0.18
    },
    {
        'descripcion': 'MSFT rendirá 14% anual',
        'activos': {'MSFT': 1.0},
        'retorno_anual': 0.14
    },
    {
        'descripcion': 'AMD superará a QCOM en 5% anual',
        'activos': {'AMD': 1.0, 'QCOM': -1.0},
        'retorno_anual': 0.05
    }
]

# =========================================================================
# 4. PARÁMETROS DE DIAGNÓSTICO Y SIMULACIÓN (BACKTESTING)
# =========================================================================
VENTANA_VOL_DIAS = 22   # Días bursátiles (~1 mes) para volatilidad móvil y ATR
VENTANA_EST_MESES = 12  # Ventana móvil de estimación (1 año) para covarianzas rolling
FREQ_REBALANCEO = 3     # Frecuencia de rebalanceo en meses (3 = trimestral)
COSTO_BPS = 5           # Fricción operativa: 5 puntos básicos (0.05%) por rotación

# =========================================================================
# 5. GESTIÓN DE ARCHIVOS DE SALIDA
# =========================================================================
OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)