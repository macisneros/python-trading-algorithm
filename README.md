# 📈 Framework de Trading Algorítmico y Gestión Cuantitativa de Portafolios

Este proyecto implementa un sistema modular orientado a objetos en Python para el **diagnóstico estadístico, análisis fundamental, optimización matemática y backtesting fuera de muestra (*out-of-sample*)** de portafolios financieros.

Combina teoría financiera clásica y moderna —incluyendo modelos de **Media-Varianza (Markowitz)**, **Risk Parity**, **Black-Litterman** calibrado con prima de riesgo estructural (EMRP), **Teorema de Black (*Two-Fund Separation*)**, **Security Market Line (SML)** y **Altman Z-Score**— sobre un universo de acciones tecnológicas frente al **SPY** como *benchmark*.

---

## 🏗️ Arquitectura del Proyecto

El código está estructurado en **5 clases principales** desacopladas, un archivo de configuración global y un script orquestador ejecutables directamente desde **PyCharm**:

```text
proyecto_trading_algoritmico/
├── config.py                # Parámetros globales (tickers, fechas, tasa libre de riesgo, EMRP, costos)
├── data_handler.py          # Clase 1: Descarga de precios ajustados, retornos y estados financieros
├── risk_diagnostics.py      # Clase 2: Riesgo de mercado, clustering, covarianza, PIR y Altman Z-Score
├── portfolio_optimizer.py   # Clase 3: Markowitz, Risk Parity, Black-Litterman y Teorema de Black
├── backtest_engine.py       # Clase 4: Simulación histórica móvil sin look-ahead bias con drift y costos
├── performance_reporter.py  # Clase 5: Métricas institucionales, SML empírica y exportación a Excel
├── main.py                  # Punto de entrada que orquesta todo el flujo de ejecución
├── requirements.txt         # Dependencias del proyecto
└── outputs/                 # Carpeta generada automáticamente con gráficos (.png) y reportes (.xlsx)
```

---

## 🧩 Descripción de los Módulos

### 1. `config.py` (Configuración Centralizada)
Define los parámetros financieros y operativos del sistema:
* **Universo de activos (`TICKERS`):** `INTC`, `NFLX`, `AMD`, `AMZN`, `NVDA`, `META`, `QCOM`, `ORCL`, `MDB`, `GOOGL`, `MSFT`.
* **Candidatos externos (`CANDIDATOS_EXTERNOS`):** `GLD`, `TLT`, `XLP`, `XLU` (evaluados para diversificación).
* **Benchmark (`BENCHMARK`):** `SPY` desde `2019-12-31`.
* **Parámetros teóricos:** Tasa libre de riesgo (`RF_ANUAL = 4.0%`), Prima de Riesgo de Mercado estructural (`EMRP_ANUAL = 5.5%`), ventana de estimación (`12` meses), rebalanceo trimestral (`3` meses) y fricción operativa (`5` puntos básicos por rotación).

### 2. `data_handler.py` — `DataHandler`
* Descarga precios históricos ajustados mediante `yfinance` y calcula retornos discretos en frecuencia **diaria** (para evaluación de *drawdowns* y volatilidad móvil) y **mensual** (para estabilizar la estimación de covarianzas).
* Extrae balances generales y estados de resultados para alimentar el análisis fundamental de solvencia.

### 3. `risk_diagnostics.py` — `RiskDiagnostics`
* **Volatilidad Móvil y Regresión de Mercado:** Calcula volatilidad anualizada en ventanas de 22 sesiones, $\beta$ sistemático, $\alpha$ y $R^2$ frente al `SPY`.
* **Agrupamiento Jerárquico (*Clustermap*):** Genera matrices de correlación de Pearson con enlace *Ward* para identificar clústeres sectoriales y detectar concentraciones de riesgo.
* **Diagnóstico de Covarianza ($T$ vs. $N$):** Evalúa el número de condición de la matriz de covarianzas muestral en ventanas cortas para prevenir singularidades.
* **Portfolio Improvement Rule (PIR):** Evalúa analíticamente si incorporar activos externos (bonos, oro o sectores defensivos) mejora el Ratio de Sharpe de la cartera tecnológica actual.
* **Altman Z-Score:** Clasifica la salud financiera de cada empresa en *Zona Segura* ($Z > 2.99$), *Zona Gris* ($1.81 \le Z \le 2.99$) o *Zona de Peligro* ($Z < 1.81$).

### 4. `portfolio_optimizer.py` — `PortfolioOptimizer`
Encapsula `Riskfolio-Lib` y resoluciones algebraicas matriciales para construir y auditar carteras óptimas:
* **Modelos de Optimización:**
  * `Max Sharpe`: Portafolio tangente de Media-Varianza.
  * `Min Risk`: Cartera de mínima varianza global.
  * `Risk Parity`: Paridad de riesgo (iguala la contribución marginal al riesgo de cada activo).
  * `Black-Litterman`: Combina el equilibrio del mercado (calibrado con aversión al riesgo estructural $\delta = \text{EMRP} / \sigma_{\text{eq}}^2$) con opiniones (*views*) absolutas y relativas del inversor.
* **Validaciones Analíticas (Benninga Cap. 8 y 9):**
  * **Teorema de Black:** Reconstruye la frontera eficiente mediante combinaciones convexas entre `Min Risk` y `Max Sharpe`.
  * **Frontera con y sin restricciones:** Cuantifica el costo de prohibir ventas en corto ($w_i \ge 0$).
  * **Auditoría Media-Varianza y Portafolio Zero-Beta:** Verifica la eficiencia teórica de las carteras resultantes.

### 5. `backtest_engine.py` — `BacktestEngine`
Simula la ejecución real de las estrategias evitando sesgos de anticipación (*look-ahead bias*):
* Utiliza ventanas móviles (*rolling windows*) de 12 meses para recalibrar los pesos únicamente con información pasada disponible en cada fecha de corte.
* Incorpora la **deriva diaria (*drift*)** de los pesos por movimientos del mercado entre fechas de rebalanceo.
* Descuenta **costos de transacción** proporcionales a la rotación (*turnover*) de la cartera en cada rebalanceo trimestral.

### 6. `performance_reporter.py` — `PerformanceReporter`
Consolida las métricas fuera de muestra (*out-of-sample*) frente al `SPY` y una cartera equiponderada (`Equal Weight`):
* Calcula **CAGR, Volatilidad anualizada, Ratio de Sharpe, Ratio de Sortino, Max Drawdown, Beta, Alpha de Jensen, Tracking Error e Information Ratio**.
* Grafica la **Security Market Line (SML) empírica** y mide el porcentaje exacto de volatilidad eliminada gracias a la diversificación.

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

| Archivo | Tipo | Descripción |
| :--- | :--- | :--- |
| `pesos_modelos_estaticos.xlsx` | Excel | Tabla comparativa de pesos (%) asignados por `Max_Sharpe`, `Min_Risk`, `Risk_Parity` y `Black_Litterman`. |
| `dona_*.png` | Gráficos | Distribución porcentual en gráfico de anillo para cada uno de los 4 modelos optimizados. |
| `frontera_eficiente.png` | Gráfico | Frontera eficiente anualizada con la ubicación comparativa de los 4 modelos. |
| `curva_capital_backtest.png` | Gráfico | Evolución acumulada de $1 invertido fuera de muestra frente al `SPY` y `Equal Weight`. |
| `security_market_line.png` | Gráfico | Plano $\beta$ vs. CAGR mostrando la SML teórica y el Alpha de Jensen realizado por cada estrategia. |
| `resultados_backtesting.xlsx` | Excel | Métricas completas de desempeño y análisis del beneficio de diversificación. |
| `portfolio_improvement_rule.xlsx` | Excel | Evaluación cuantitativa de candidatos externos frente al umbral de mejora de Sharpe. |
| `diagnostico_altman_zscore.xlsx` | Excel | Ratios financieros ($X_1$–$X_5$) y puntaje de solvencia crediticia de las 11 empresas. |