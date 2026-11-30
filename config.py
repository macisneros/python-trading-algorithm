import os

# Universo principal de activos (11 acciones tecnológicas)
TICKERS = [
    'INTC', 'NFLX', 'AMD', 'AMZN', 'NVDA',
    'META', 'QCOM', 'ORCL', 'MDB', 'GOOGL', 'MSFT'
]

# Activos candidatos externos para evaluar con la Portfolio Improvement Rule
CANDIDATOS_EXTERNOS = ['GLD', 'TLT', 'XLP', 'XLU']

BENCHMARK = 'SPY'
START_DATE = '2019-12-31'

# Parámetros financieros y teóricos (Luehrman)
RF_ANUAL = 0.04
RF_MENSUAL = RF_ANUAL / 12
EMRP_ANUAL = 0.055          # Equity Market Risk Premium estructural (5.5% anual)
EMRP_MENSUAL = EMRP_ANUAL / 12

# Parámetros de simulación y diagnóstico
VENTANA_VOL_DIAS = 22
VENTANA_EST_MESES = 12
FREQ_REBALANCEO = 3         # Rebalanceo trimestral
COSTO_BPS = 5               # 5 puntos básicos (0.05%) por rotación

OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)