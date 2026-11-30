import os

# Universo principal de activos (11 acciones tecnológicas)
TICKERS = [
    'INTC', 'NFLX', 'AMD', 'AMZN', 'NVDA',
    'META', 'QCOM', 'ORCL', 'MDB', 'GOOGL', 'MSFT'
]

# Agrupación estructural por clústeres (para control de exposición y correlación)
CLUSTERS = {
    'Semis_Google': ['QCOM', 'AMD', 'INTC', 'GOOGL'],
    'MegaCap_Cloud': ['META', 'NFLX', 'NVDA', 'MSFT', 'AMZN', 'ORCL'],
    'Independiente': ['MDB']
}

# Activos candidatos externos para evaluar con la Portfolio Improvement Rule
CANDIDATOS_EXTERNOS = ['GLD', 'TLT', 'XLP', 'XLU']

BENCHMARK = 'SPY'
START_DATE = '2019-12-31'

# Parámetros financieros y teóricos (Luehrman)
RF_ANUAL = 0.04
RF_MENSUAL = RF_ANUAL / 12
EMRP_ANUAL = 0.055          # Equity Market Risk Premium estructural (5.5% anual)
EMRP_MENSUAL = EMRP_ANUAL / 12

# =========================================================================
# PARÁMETROS DEL MODELO BLACK-LITTERMAN (VIEWS Y PESOS DE EQUILIBRIO)
# =========================================================================
# Pesos de equilibrio referenciales (None = equiponderado 1/N; o diccionario por ticker)
BL_PESOS_EQUILIBRIO = None

# Opiniones (Views) expresadas en retorno ANUAL esperado:
# - Opinión absoluta: {'TICKER': 1.0} con retorno esperado anual (ej. 0.18 = 18% anual)
# - Opinión relativa: {'GANADOR': 1.0, 'PERDEDOR': -1.0} con diferencial anual esperado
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

# Parámetros de simulación y diagnóstico
VENTANA_VOL_DIAS = 22
VENTANA_EST_MESES = 12
FREQ_REBALANCEO = 3         # Rebalanceo trimestral
COSTO_BPS = 5               # 5 puntos básicos (0.05%) por rotación

OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)