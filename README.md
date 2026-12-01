# 📈 Framework de Trading Algorítmico y Gestión Cuantitativa de Portafolios

Este proyecto implementa un sistema modular orientado a objetos en **Python 3.12** con una interfaz web interactiva en **Streamlit** para el **diagnóstico estadístico, análisis fundamental, optimización matemática, backtesting fuera de muestra (*out-of-sample*), ejecución táctica de swing trading y exportación ejecutiva en PDF** sobre portafolios financieros.

Combina teoría financiera institucional —incluyendo modelos de **Media-Varianza (Markowitz)**, **Risk Parity**, **Black-Litterman** calibrado con prima de riesgo estructural (EMRP) y *views* dinámicos, **Teorema de Black (*Two-Fund Separation*)**, **Security Market Line (SML)**, **Portfolio Improvement Rule (PIR)** y **Altman Z-Score**— con un motor de confluencia técnica de **8 indicadores y 6 estrategias** sobre un universo personalizable de activos frente al **SPY** como *benchmark*.

---

## 🏗️ Arquitectura del Proyecto

El código está estructurado en **6 clases principales** desacopladas, un generador de reportes PDF, un archivo de configuración global, un dashboard web (`app.py`) y un orquestador central (`main.py`) que permite alternar entre ejecución *backend* por consola e interfaz gráfica:

```text
proyecto_trading_algoritmico/
├── config.py                  # Parámetros globales por defecto (tickers, fechas, tasa libre de riesgo, EMRP, costos)
├── data_handler.py            # Clase 1: Descarga de precios ajustados (OHLCV), retornos y estados financieros
├── risk_diagnostics.py        # Clase 2: Riesgo sistemático (Beta/R²), clustering, covarianza, PIR y Altman Z-Score
├── portfolio_optimizer.py     # Clase 3: Markowitz, Risk Parity, Black-Litterman y Teorema de Black
├── backtest_engine.py         # Clase 4: Simulación histórica móvil sin look-ahead bias con drift, turnover y costos
├── performance_reporter.py    # Clase 5: Métricas institucionales, SML empírica y exportación a Excel
├── tactical_trade_advisor.py  # Clase 6: Motor técnico de swing trading, confluencia y tableros visuales
├── pdf_reporter.py            # Generador de reportes ejecutivos en PDF (FPDF2 + Kaleido) desde la sesión activa
├── app.py                     # Dashboard web interactivo en Streamlit con 4 pestañas y barra lateral dinámica
├── main.py                    # Punto de entrada único: ejecuta el backend (sin flags) o levanta la UI (-ui)
├── requirements.txt           # Dependencias del proyecto (Python 3.12)
└── outputs/                   # Carpeta generada automáticamente con gráficos (.png) y reportes (.xlsx)
    └── tableros_decision/     # Tableros tácticos de 2 paneles por cada modelo de optimización
```

---

## 🖥️ Interfaz Web Interactiva (`app.py`)

Al ejecutar el proyecto con el parámetro `-ui`, se despliega el dashboard web en **Streamlit** para operar todo el pipeline cuantitativo en tiempo real sin editar código:

- **Gestión Dinámica del Universo de Activos (`st.pills`):** Permite agregar múltiples *tickers* y candidatos externos mediante texto libre (separados por coma o punto y coma) y eliminarlos con un solo clic.
- **Constructor Dinámico de Views Black-Litterman:** Permite crear y eliminar opiniones (**Absolutas** de retorno esperado o **Relativas** de *spread* entre pares de activos) vinculadas dinámicamente al universo activo.
- **Controles de Simulación y Riesgo:** Ajuste interactivo de fecha inicial, frecuencia de rebalanceo (`1`, `3`, `6` o `12` meses), costos de transacción en *basis points* (`0–30 bps`), capital total (`$`) y riesgo máximo por operación (`0.5%–5.0%`).
- **4 Pestañas Analíticas:**
  1. **Riesgo & Diagnóstico:** Mapa Rentabilidad vs. Riesgo, volatilidad móvil de 22 días, estabilidad de matriz de covarianza, histogramas gaussianos con VaR 95% y cuadro de estadística descriptiva, *clustermap* jerárquico, Beta vs. $R^2$, no-normalidad y Altman Z-Score.
  2. **Optimización Estática:** Comparativa de pesos por modelo, gráfico de dona, capital vs. contribución al riesgo, fronteras eficientes en secciones desplegables y evaluación de candidatos externos mediante la *Portfolio Improvement Rule* ($\Delta$ Sharpe).
  3. **Backtesting Out-of-Sample:** Curvas acumuladas y de *drawdown* neto de costos frente a `SPY` y `Equal Weight`, métricas institucionales, tabla de desglose de **Rotación (Turnover) y Costos de Transacción Aplicados**, y Security Market Line (SML).
  4. **Mesa Táctica & Ejecución:** Selección de cartera base, tablero táctico de 2 paneles renderizado con capital y riesgo configurados, y tablas detalladas de los 8 indicadores técnicos y 6 estrategias de entrada.
- **Exportación Instantánea a PDF:** Botón en la barra lateral que captura en memoria los parámetros activos, los *views* de Black-Litterman, todas las gráficas interactivas de Plotly, los gráficos diagnósticos y las tablas de la sesión en un único archivo `.pdf` descargable.

---

## 🧩 Descripción de los Módulos

### 1. `config.py` (Configuración Centralizada)
Define los parámetros financieros y operativos iniciales del sistema:
- **Universo de activos por defecto (`TICKERS`):** `INTC`, `NFLX`, `AMD`, `AMZN`, `NVDA`, `META`, `QCOM`, `ORCL`, `MDB`, `GOOGL`, `MSFT`.
- **Candidatos externos por defecto (`CANDIDATOS_EXTERNOS`):** `GLD`, `TLT`, `XLP`, `XLU`.
- **Benchmark (`BENCHMARK`):** `SPY` desde `2019-12-31`.
- **Parámetros teóricos:** Tasa libre de riesgo (`RF_ANUAL = 4.0%`), Prima de Riesgo de Mercado estructural (`EMRP_ANUAL = 5.5%`), ventana de estimación (`12` meses), rebalanceo trimestral (`3` meses) y fricción operativa (`5` puntos básicos por rotación).

### 2. `data_handler.py` — `DataHandler`
- Descarga precios históricos ajustados (`Open`, `High`, `Low`, `Close`, `Volume`) mediante `yfinance` y calcula retornos discretos en frecuencia **diaria** (para evaluación de *drawdowns*, volatilidad móvil y análisis técnico) y **mensual** (para estabilizar la estimación de covarianzas).
- Extrae balances generales y estados de resultados para alimentar el análisis fundamental de solvencia.

### 3. `risk_diagnostics.py` — `RiskDiagnostics`
- **Volatilidad Móvil y Descomposición de Riesgo ($\beta$ vs. $R^2$):** Calcula volatilidad anualizada en ventanas de 22 sesiones, $\beta$ sistemático, $\alpha$ y $R^2$ frente al `SPY`, exportando tanto tablas como gráficos diagnósticos.
- **Agrupamiento Jerárquico (*Clustermap*):** Genera matrices de correlación de Pearson con enlace *Ward* para identificar clústeres sectoriales y detectar concentraciones de riesgo.
- **Diagnóstico de Covarianza ($T$ vs. $N$):** Evalúa el número de condición de la matriz de covarianzas muestral en ventanas cortas para prevenir singularidades (justificando el uso de contracción *Ledoit-Wolf*).
- **Portfolio Improvement Rule (PIR):** Evalúa analíticamente y gráficamente si incorporar activos externos mejora el Ratio de Sharpe de la cartera base.
- **Altman Z-Score:** Clasifica la salud financiera de cada empresa en *Zona Segura* ($Z > 2.99$), *Zona Gris* ($1.81 \le Z \le 2.99$) o *Zona de Peligro* ($Z < 1.81$).

### 4. `portfolio_optimizer.py` — `PortfolioOptimizer`
Encapsula `Riskfolio-Lib` y resoluciones algebraicas matriciales para construir y auditar carteras óptimas:
- **Modelos de Optimización:** `Max Sharpe`, `Min Risk`, `Risk Parity` y `Black-Litterman` (calibrado con aversión al riesgo estructural $\delta = \text{EMRP} / \sigma_{\text{eq}}^2$ y matrices $P, Q$ dinámicas).
- **Validaciones Analíticas:** Reconstrucción de frontera mediante el **Teorema de Black**, comparación con/sin restricciones de venta en corto ($w_i \ge 0$) y auditoría Media-Varianza.

### 5. `backtest_engine.py` — `BacktestEngine`
Simula la ejecución histórica evitando sesgos de anticipación (*look-ahead bias*):
- Recalibra pesos en ventanas móviles (*rolling windows*) usando exclusivamente datos pasados disponibles en cada corte.
- Incorpora la **deriva diaria (*drift*)** de los pesos por movimientos del mercado entre rebalanceos.
- Descuenta **costos de transacción** proporcionales a la rotación (*turnover*) en cada rebalanceo (incluyendo el benchmark interno `Equal Weight`) y expone el desglose acumulado en `resumen_costos`.

### 6. `performance_reporter.py` — `PerformanceReporter`
Consolida las métricas fuera de muestra (*out-of-sample*) frente al `SPY` y `Equal Weight`:
- Calcula **CAGR, Volatilidad anualizada, Ratio de Sharpe, Ratio de Sortino, Max Drawdown, Beta, Alpha de Jensen, Tracking Error e Information Ratio**.
- Grafica la **Security Market Line (SML) empírica** y exporta resultados a Excel.

### 7. `tactical_trade_advisor.py` — `TacticalTradeAdvisor`
Traduce las asignaciones óptimas en señales accionables de **Swing Trading**:
- **Diagnóstico de 8 Indicadores Técnicos (Cuadro 1):** `Precio > SMA 50`, `Precio > SMA 200`, `RSI (14)`, `MACD Histograma`, `ADX (14)`, `Bollinger %B`, `Fuerza Relativa (RS vs. SPY)` y `Flujo Institucional (OBV)`.
- **Consenso de 6 Estrategias de Entrada (Cuadro 2):** Cruce de Medias, Ruptura de 20 días, Momentum MACD+RSI, Pullback a EMA 21, Tendencia Fuerte ADX y Compresión/Flujo Bollinger+OBV.
- **Dimensionamiento de Posición:** Calcula el número exacto de acciones a operar cruzando el capital asignado por el modelo cuantitativo con el riesgo máximo por operación y el *Stop-Loss* basado en ATR.

### 8. `pdf_reporter.py` — `QuantReportPDF`
Compila mediante `fpdf2` y `kaleido` el estado instantáneo del dashboard (configuración, *views* activos, tablas de métricas, gráficas vectoriales de Plotly exportadas a alta resolución e imágenes diagnósticas) en un reporte PDF multipágina listo para descargar.

---

## ⚙️ Instalación y Ejecución (Python 3.12)

1. **Clonar o abrir el proyecto** y crear un entorno virtual con **Python 3.12**:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate  # En Windows: .venv\Scripts\activate
   ```
2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Ejecución desde `main.py`:**
   - **Modo Interfaz Gráfica (Dashboard Web en Streamlit):**
     ```bash
     python main.py -ui
     ```
   - **Modo Backend / Batch por Consola (generación directa en `outputs/`):**
     ```bash
     python main.py
     ```

---

## 📊 Entregables Generados

Al ejecutar el sistema se generan automáticamente en `outputs/` (y en descarga directa desde la UI):

| Archivo / Carpeta | Tipo | Descripción |
| :--- | :--- | :--- |
| `Reporte_Cuantitativo_YYYYMMDD_HHMM.pdf` | PDF (UI) | Reporte ejecutivo instantáneo con parámetros, *views*, tablas y todas las gráficas de la sesión. |
| `pesos_modelos_estaticos.xlsx` | Excel | Tabla comparativa de pesos (%) asignados por `Max_Sharpe`, `Min_Risk`, `Risk_Parity` y `Black_Litterman`. |
| `frontera_eficiente.png` | Gráfico | Frontera eficiente anualizada con la ubicación comparativa de los modelos optimizados. |
| `diagnostico_beta_r2.png` | Gráfico | Descomposición visual de riesgo sistemático ($\beta$) frente a poder explicativo del mercado ($R^2$). |
| `portfolio_improvement_rule.xlsx` / `.png` | Excel / Gráfico | Evaluación cuantitativa y visual de candidatos externos frente al umbral de mejora de Sharpe. |
| `diagnostico_altman_zscore.xlsx` | Excel | Ratios financieros ($X_1$–$X_5$) y puntaje de solvencia crediticia de las empresas evaluadas. |
| `reporte_performance_backtest.xlsx` | Excel | Métricas completas fuera de muestra y análisis del beneficio de diversificación. |
| `security_market_line.png` | Gráfico | Plano $\beta$ vs. CAGR mostrando la SML teórica y el Alpha de Jensen realizado por cada estrategia. |
| `tableros_decision/tablero_decision_*.png` | Gráficos | Tablero visual de 2 paneles por modelo cruzando el Score Técnico Integral (0–10), el capital asignado ($) y el semáforo de los 8 indicadores. |