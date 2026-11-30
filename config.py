"""
Módulo de Configuración Global (config.py)
------------------------------------------
Centraliza todos los hiperparámetros financieros, el universo de activos,
las opiniones subjetivas (views) del modelo Black-Litterman, los parámetros
de simulación del backtesting y la gestión de directorios de salida.
"""

import os

# =========================================================================
# 1. UNIVERSO DE INVERSIÓN Y REFERENCIA (BENCHMARK)
# =========================================================================
# Universo principal compuesto por 13 acciones de alta liquidez:
# - 11 tecnológicas (semiconductores, nube, software y mega-caps)
# - 2 defensivas de consumo básico ('PG', 'WMT') para diversificación sectorial
TICKERS = [
    'INTC', 'NFLX', 'AMD', 'AMZN', 'NVDA',
    'META', 'QCOM', 'ORCL', 'MDB', 'GOOGL', 'MSFT',
    'PG', 'WMT'
]

# Activos descorrelacionados o defensivos (oro, bonos del Tesoro, consumo básico,
# servicios públicos) evaluados mediante la Portfolio Improvement Rule (PIR)
# para verificar analíticamente si su inclusión mejora el Ratio de Sharpe base.
CANDIDATOS_EXTERNOS = ['GLD', 'TLT', 'XLP', 'XLU']

# Índice de referencia del mercado (S&P 500 ETF) y fecha de inicio del histórico
BENCHMARK = 'SPY'
START_DATE = '2019-12-31'

# =========================================================================
# 2. PARÁMETROS FINANCIEROS Y TEÓRICOS (CAPM / LUEHRMAN)
# =========================================================================
RF_ANUAL = 0.04                 # Tasa libre de riesgo anualizada (4.0%)
RF_MENSUAL = RF_ANUAL / 12      # Equivalente mensual para cálculo de exceso de retorno

EMRP_ANUAL = 0.055              # Prima de Riesgo de Mercado estructural (5.5% anual)
EMRP_MENSUAL = EMRP_ANUAL / 12  # Equivalente mensual para calibrar retornos de equilibrio

# =========================================================================
# 3. OPINIONES DEL MODELO BLACK-LITTERMAN (VIEWS)
# =========================================================================
# Matriz de opiniones subjetivas (Views) del gestor expresadas en retorno ANUAL:
# - Opinión absoluta: {'TICKER': 1.0} -> El activo rendirá X% anual.
# - Opinión relativa: {'GANADOR': 1.0, 'PERDEDOR': -1.0} -> Diferencial anual esperado
#   entre el activo ganador (+1.0) y el perdedor (-1.0).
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
VENTANA_VOL_DIAS = 22           # Días bursátiles (~1 mes) para volatilidad móvil y ATR

# Ventana móvil de estimación (en meses) para covarianzas y optimización rolling:
# - None: escalado automático seguro (T >= 2 * N tickers, mínimo 12 meses) para evitar
#   matrices de covarianza singulares al añadir más activos.
# - int (ej. 24): fuerza una ventana fija de N meses.
VENTANA_EST_MESES = None

FREQ_REBALANCEO = 3             # Frecuencia de rebalanceo en meses (3 = trimestral)
COSTO_BPS = 5                   # Fricción operativa: 5 puntos básicos (0.05%) por rotación

# =========================================================================
# 5. GESTIÓN DE ARCHIVOS DE SALIDA
# =========================================================================
OUTPUT_DIR = 'outputs'          # Directorio raíz donde se guardan gráficos (.png) y reportes (.xlsx)
os.makedirs(OUTPUT_DIR, exist_ok=True)