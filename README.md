# 📈 Framework de Trading Algorítmico y Gestión Cuantitativa de Portafolios

Este proyecto implementa un sistema modular orientado a objetos en Python para el **diagnóstico estadístico, análisis fundamental, optimización matemática, backtesting fuera de muestra (*out-of-sample*) y ejecución táctica de swing trading** sobre portafolios financieros.

Combina teoría financiera institucional —incluyendo modelos de **Media-Varianza (Markowitz)**, **Risk Parity**, **Black-Litterman** calibrado con prima de riesgo estructural (EMRP), **Teorema de Black (*Two-Fund Separation*)**, **Security Market Line (SML)**, **Portfolio Improvement Rule (PIR)** y **Altman Z-Score**— con un motor de confluencia técnica de **8 indicadores y 6 estrategias** sobre un universo de acciones tecnológicas frente al **SPY** como *benchmark*.

---

## 🏗️ Arquitectura del Proyecto

El código está estructurado en **6 clases principales** desacopladas, un archivo de configuración global y un script orquestador ejecutables directamente desde **PyCharm**:

```text
proyecto_trading_algoritmico/
├── config.py                  # Parámetros globales (tickers, fechas, tasa libre de riesgo, EMRP, costos)
├── data_handler.py            # Clase 1: Descarga de precios ajustados (OHLCV), retornos y estados financieros
├── risk_diagnostics.py        # Clase 2: Riesgo sistemático (Beta/R²), clustering, covarianza, PIR y Altman Z-Score
├── portfolio_optimizer.py     # Clase 3: Markowitz, Risk Parity, Black-Litterman y Teorema de Black
├── backtest_engine.py         # Clase 4: Simulación histórica móvil sin look-ahead bias con drift y costos
├── performance_reporter.py    # Clase 5: Métricas institucionales, SML empírica y exportación a Excel
├── tactical_trade_advisor.py  # Clase 6: Motor técnico de swing trading, confluencia y tableros visuales
├── main.py                    # Punto de entrada que orquesta todo el flujo de ejecución
├── requirements.txt           # Dependencias del proyecto
└── outputs/                   # Carpeta generada automáticamente con gráficos (.png) y reportes (.xlsx)
    └── tableros_decision/     # Tableros tácticos de 2 paneles por cada modelo de optimización
```

---

## 🧩 Descripción de los Módulos

### 1. `config.py` (Configuración Centralizada)
Define los parámetros financieros y operativos del sistema:
- **Universo de activos (`TICKERS`):** `INTC`, `NFLX`, `AMD`, `AMZN`, `NVDA`, `META`, `QCOM`, `ORCL`, `MDB`, `GOOGL`, `MSFT`.
- **Candidatos externos (`CANDIDATOS_EXTERNOS`):** `GLD`, `TLT`, `XLP`, `XLU` (evaluados para diversificación).
- **Benchmark (`BENCHMARK`):** `SPY` desde `2019-12-31`.
- **Parámetros teóricos:** Tasa libre de riesgo (`RF_ANUAL = 4.0%`), Prima de Riesgo de Mercado estructural (`EMRP_ANUAL = 5.5%`), ventana de estimación (`12` meses), rebalanceo trimestral (`3` meses) y fricción operativa (`5` puntos básicos por rotación).

### 2. `data_handler.py` — `DataHandler`
- Descarga precios históricos ajustados (`Open`, `High`, `Low`, `Close`, `Volume`) mediante `yfinance` y calcula retornos discretos en frecuencia **diaria** (para evaluación de *drawdowns*, volatilidad móvil y análisis técnico) y **mensual** (para estabilizar la estimación de covarianzas).
- Extrae balances generales y estados de resultados para alimentar el análisis fundamental de solvencia.

### 3. `risk_diagnostics.py` — `RiskDiagnostics`
- **Volatilidad Móvil y Descomposición de Riesgo ($\beta$ vs. $R^2$):** Calcula volatilidad anualizada en ventanas de 22 sesiones, $\beta$ sistemático, $\alpha$ y $R^2$ frente al `SPY`, exportando tanto tablas como gráficos diagnósticos.
- **Agrupamiento Jerárquico (*Clustermap*):** Genera matrices de correlación de Pearson con enlace *Ward* para identificar clústeres sectoriales y detectar concentraciones de riesgo.
- **Diagnóstico de Covarianza ($T$ vs. $N$):** Evalúa el número de condición de la matriz de covarianzas muestral en ventanas cortas para prevenir singularidades (justificando el uso de contracción *Ledoit-Wolf*).
- **Portfolio Improvement Rule (PIR):** Evalúa analíticamente y gráficamente si incorporar activos externos (oro, bonos o sectores defensivos) mejora el Ratio de Sharpe de la cartera tecnológica actual.
- **Altman Z-Score:** Clasifica la salud financiera de cada empresa en *Zona Segura* ($Z > 2.99$), *Zona Gris* ($1.81 \le Z \le 2.99$) o *Zona de Peligro* ($Z < 1.81$).

### 4. `portfolio_optimizer.py` — `PortfolioOptimizer`
Encapsula `Riskfolio-Lib` y resoluciones algebraicas matriciales para construir y auditar carteras óptimas:
- **Modelos de Optimización:**
  - `Max Sharpe`: Portafolio tangente de Media-Varianza.
  - `Min Risk`: Cartera de mínima varianza global.
  - `Risk Parity`: Paridad de riesgo (iguala la contribución marginal al riesgo de cada activo).
  - `Black-Litterman`: Combina el equilibrio del mercado (calibrado con aversión al riesgo estructural $\delta = \text{EMRP} / \sigma_{\text{eq}}^2$) con opiniones (*views*) absolutas y relativas del inversor.
- **Validaciones Analíticas (Benninga Cap. 8 y 9):**
  - **Teorema de Black:** Reconstruye la frontera eficiente mediante combinaciones convexas entre `Min Risk` y `Max Sharpe`.
  - **Frontera con y sin restricciones:** Cuantifica el costo de prohibir ventas en corto ($w_i \ge 0$).
  - **Auditoría Media-Varianza y Portafolio Zero-Beta:** Verifica la eficiencia teórica de las carteras resultantes.

### 5. `backtest_engine.py` — `BacktestEngine`
Simula la ejecución real de las estrategias evitando sesgos de anticipación (*look-ahead bias*):
- Utiliza ventanas móviles (*rolling windows*) de 12 meses para recalibrar los pesos únicamente con información pasada disponible en cada fecha de corte.
- Incorpora la **deriva diaria (*drift*)** de los pesos por movimientos del mercado entre fechas de rebalanceo.
- Descuenta **costos de transacción** proporcionales a la rotación (*turnover*) de la cartera en cada rebalanceo trimestral.

### 6. `performance_reporter.py` — `PerformanceReporter`
Consolida las métricas fuera de muestra (*out-of-sample*) frente al `SPY` y una cartera equiponderada (`Equal Weight`):
- Calcula **CAGR, Volatilidad anualizada, Ratio de Sharpe, Ratio de Sortino, Max Drawdown, Beta, Alpha de Jensen, Tracking Error e Information Ratio**.
- Grafica la **Security Market Line (SML) empírica** y mide el porcentaje exacto de volatilidad eliminada gracias a la diversificación.

### 7. `tactical_trade_advisor.py` — `TacticalTradeAdvisor`
Traduce las asignaciones óptimas de portafolio en señales accionables de **Swing Trading** mediante un motor de doble validación:
- **Diagnóstico de 8 Indicadores Técnicos (Cuadro 1):** Evalúa `Precio > SMA 50`, `Precio > SMA 200`, `RSI (14)`, `MACD Histograma`, `ADX (14)`, `Bollinger %B`, `Fuerza Relativa (RS vs. SPY)` y `Flujo Institucional (OBV)`.
- **Consenso de 6 Estrategias de Entrada (Cuadro 2):** Cruce de Medias, Ruptura de 20 días, Momentum MACD+RSI, Pullback a EMA 21, Tendencia Fuerte ADX y Compresión/Flujo Bollinger+OBV.
- **Score Técnico Integral (0 a 10):** Pondera **50% salud de indicadores** (criterio conservador donde solo los estados favorables en verde suman puntos) y **50% consenso de estrategias** para determinar el *timing* de entrada, niveles de *Stop-Loss* (basados en ATR) y *Take-Profit*.

---

## ⚙️ Instalación y Ejecución en PyCharm

1. **Clonar o abrir el proyecto** en PyCharm y activar un entorno virtual (`.venv` con Python 3.10+).
2. **Instalar dependencias** desde la terminal integrada:
   ```bash
   pip install -r requirements.txt
   ```
3. **Ejecutar el flujo completo:**
   ```bash
   python main.py
   ```
   *(O hacer clic derecho sobre `main.py` $\rightarrow$ **Run 'main'**).*

---

## 📊 Entregables Generados en `outputs/`

Al finalizar la ejecución, encontrarás automáticamente en la carpeta `outputs/`:

| Archivo / Carpeta | Tipo | Descripción |
| :--- | :--- | :--- |
| `pesos_modelos_estaticos.xlsx` | Excel | Tabla comparativa de pesos (%) asignados por `Max_Sharpe`, `Min_Risk`, `Risk_Parity` y `Black_Litterman`. |
| `dona_*.png` | Gráficos | Distribución porcentual en gráfico de anillo para cada uno de los 4 modelos optimizados. |
| `frontera_eficiente.png` | Gráfico | Frontera eficiente anualizada con la ubicación comparativa de los 4 modelos. |
| `diagnostico_beta_r2.png` | Gráfico | Descomposición visual de riesgo sistemático ($\beta$) frente a poder explicativo del mercado ($R^2$). |
| `portfolio_improvement_rule.xlsx` / `.png` | Excel / Gráfico | Evaluación cuantitativa y visual de candidatos externos frente al umbral de mejora de Sharpe. |
| `diagnostico_altman_zscore.xlsx` | Excel | Ratios financieros ($X_1$–$X_5$) y puntaje de solvencia crediticia de las 11 empresas. |
| `curva_capital_backtest.png` | Gráfico | Evolución acumulada de $1 invertido fuera de muestra frente al `SPY` y `Equal Weight`. |
| `security_market_line.png` | Gráfico | Plano $\beta$ vs. CAGR mostrando la SML teórica y el Alpha de Jensen realizado por cada estrategia. |
| `resultados_backtesting.xlsx` | Excel | Métricas completas de desempeño y análisis del beneficio de diversificación. |
| `plan_tactico_swing_trading.xlsx` | Excel | Matriz de indicadores técnicos, consenso de estrategias, capital asignado ($) y niveles de gestión de riesgo. |
| `tableros_decision/tablero_decision_*.png` | Gráficos (4) | Tablero visual de 2 paneles por modelo (`Max_Sharpe`, `Min_Risk`, `Risk_Parity`, `Black_Litterman`) cruzando el Score Técnico Integral (0–10), el capital asignado ($) y el semáforo de los 8 indicadores. |