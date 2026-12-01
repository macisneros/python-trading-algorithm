"""
Orquestador Principal del Pipeline Cuantitativo (main.py)
---------------------------------------------------------
Coordina de extremo a extremo la ejecución del sistema de gestión de portafolios:
1. Ingesta y limpieza de series de precios históricos (DataHandler).
2. Diagnóstico estadístico, estructural y de covarianza (RiskDiagnostics).
3. Optimización estática de 4 modelos y auditoría teórica CAPM/Benninga (PortfolioOptimizer).
4. Evaluación de activos externos mediante la Portfolio Improvement Rule (PIR).
5. Simulación histórica fuera de muestra con costos y drift (BacktestEngine).
6. Generación de métricas institucionales y Security Market Line (PerformanceReporter).
7. Análisis fundamental de solvencia crediticia mediante Altman Z-Score.
8. Visualización del plano Riesgo-Retorno del universo de activos.
9. Asesoría táctica de entrada, sizing y stop-loss para los 4 modelos (TacticalTradeAdvisor).
"""

import os
import subprocess
import sys
import warnings
import pandas as pd
import yfinance as yf
import config
from data_handler import DataHandler
from risk_diagnostics import RiskDiagnostics
from portfolio_optimizer import PortfolioOptimizer
from backtest_engine import BacktestEngine
from performance_reporter import PerformanceReporter
from tactical_trade_advisor import TacticalTradeAdvisor

# Silenciar advertencias no críticas de librerías numéricas/estadísticas en consola
warnings.filterwarnings("ignore", category=UserWarning)

# Configurar consola (PyCharm/terminal) para imprimir DataFrames completos sin truncar columnas
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)


def construir_views_bl(
        tickers: list[str],
        views_config: list[dict] = config.BL_VIEWS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construye dinámicamente las matrices P (selección de activos) y Q (retornos esperados)
    requeridas por el modelo Black-Litterman a partir de la configuración en `config.BL_VIEWS`.

    Args:
        tickers (list[str]): Lista ordenada de símbolos bursátiles del universo.
        views_config (list[dict], optional): Lista de diccionarios con las opiniones
            ('activos' y 'retorno_anual'). Por defecto usa `config.BL_VIEWS`.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - P: Matriz K x N con ponderaciones +1/-1 para opiniones absolutas o relativas.
            - Q: Vector columna K x 1 con los retornos esperados escalados a frecuencia mensual.
    """
    filas_p, valores_q = [], []

    for view in views_config:
        mapa_activos = view['activos']
        # Asignar 0.0 a los activos que no participan en la opinión actual
        fila = [mapa_activos.get(t, 0.0) for t in tickers]
        filas_p.append(fila)
        # Escalar retorno esperado anual a frecuencia mensual para alinear con `y_mensual`
        valores_q.append(view['retorno_anual'] / 12)

    P = pd.DataFrame(filas_p, columns=tickers)
    Q = pd.DataFrame(valores_q)
    return P, Q


def main() -> None:
    """
    Ejecuta secuencialmente las 9 etapas del pipeline cuantitativo y exporta
    todos los reportes en Excel y gráficos PNG dentro de `config.OUTPUT_DIR`.
    """
    # =========================================================================
    # PASO 1: INGESTA Y PREPROCESAMIENTO DE DATOS DE MERCADO
    # =========================================================================
    print("1. Descargando datos históricos...")
    data = DataHandler(config.TICKERS, config.BENCHMARK, config.START_DATE)
    y_diario, spy_diario = data.obtener_retornos_diarios()
    y_mensual = data.obtener_retornos_mensuales()

    # =========================================================================
    # PASO 2: DIAGNÓSTICO ESTADÍSTICO, CLÚSTERES Y MATRIZ DE COVARIANZA
    # =========================================================================
    print("2. Ejecutando diagnósticos estadísticos, de mercado y covarianza...")
    diag = RiskDiagnostics(y_diario, y_mensual, output_dir=config.OUTPUT_DIR)
    diag.analizar_volatilidad_movil(ventana=config.VENTANA_VOL_DIAS)
    diag.graficar_correlaciones_y_clusters()

    # Regresión CAPM individual contra SPY (Alpha, Beta y R^2)
    df_reg = diag.analizar_regresion_mercado(spy_diario)
    diag.graficar_beta_y_r2(df_reg)

    # Error estándar de estimación y pruebas de normalidad (Jarque-Bera, asimetría, curtosis)
    df_incertidumbre = diag.analizar_incertidumbre_estimacion()
    diag.graficar_incertidumbre_y_no_normalidad(df_incertidumbre)
    diag.graficar_histogramas_retornos()

    # Condicionamiento numérico de la matriz de covarianza (Muestral vs. Ledoit-Wolf)
    df_cov_diag = diag.diagnosticar_matriz_covarianza(ventana_meses=config.VENTANA_EST_MESES)
    print("\nDiagnóstico de Matriz de Covarianza:")
    print(df_cov_diag)

    # Exportar y mostrar resumen estadístico descriptivo (media, cuartiles, volatilidad)
    desc_diario, desc_mensual = diag.exportar_estadisticas_descriptivas()
    print("\nEstadísticas Descriptivas Mensuales (Media, Desv. Estándar y Cuartiles):")
    print(desc_mensual[
              ['Media', 'Desv_Estandar', 'Cuartil_1_(25%)', 'Mediana_Q2_(50%)',
               'Cuartil_3_(75%)', 'Retorno_Anualizado', 'Volatilidad_Anualizada']
          ].round(4))

    # =========================================================================
    # PASO 3: OPTIMIZACIÓN DE CARTERAS Y VALIDACIÓN TEÓRICA (BENNINGA CAP. 8-9)
    # =========================================================================
    print("\n3. Optimizando carteras y ejecutando validaciones de Benninga (Cap. 8 y 9)...")
    P, Q = construir_views_bl(config.TICKERS)
    opt = PortfolioOptimizer(
        y_mensual,
        rf_mensual=config.RF_MENSUAL,
        emrp_mensual=config.EMRP_MENSUAL,
        method_cov='ledoit',
        output_dir=config.OUTPUT_DIR
    )

    # Resolver y comparar Max Sharpe, Min Risk, Risk Parity y Black-Litterman
    tabla_pesos = opt.comparar_y_exportar_modelos(P, Q)
    print("\nPesos Óptimos Estáticos (%):")
    print((tabla_pesos * 100).round(2))

    # Auditar eficiencia Media-Varianza y calcular el Portafolio Zero-Beta (Black 1972)
    df_audit = opt.auditar_eficiencia_mv(tabla_pesos)
    print("\nAuditoría de Eficiencia Media-Varianza (Benninga Proposiciones 3-4):")
    print(df_audit)

    w_tangente_irrestricto = opt.resolver_envolvente_analitica(constante_c_anual=config.RF_ANUAL)
    zb_info = opt.calcular_portafolio_zero_beta(w_tangente_irrestricto)
    print(
        f"\nPortafolio Zero-Beta (Black 1972) -> Tasa libre de riesgo implícita: "
        f"{zb_info['retorno_implicito_rf_anual (%)']}% "
        f"(Covarianza con Tangente: {zb_info['covarianza_con_P']})"
    )

    # =========================================================================
    # PASO 4: EVALUACIÓN DE DIVERSIFICACIÓN EXTERNA (PORTFOLIO IMPROVEMENT RULE)
    # =========================================================================
    print("\n4. Evaluando candidatos externos con Portfolio Improvement Rule...")
    df_mejora = diag.evaluar_mejora_portafolio(
        pesos_base=tabla_pesos['Black_Litterman'],
        tickers_candidatos=config.CANDIDATOS_EXTERNOS,
        start_date=config.START_DATE,
        rf_anual=config.RF_ANUAL
    )
    print(df_mejora)
    diag.graficar_mejora_portafolio(df_mejora)

    # =========================================================================
    # PASO 5: SIMULACIÓN HISTÓRICA OUT-OF-SAMPLE (BACKTESTING)
    # =========================================================================
    print("\n5. Ejecutando Backtesting Out-of-Sample...")
    bt = BacktestEngine(
        y_diario=y_diario,
        y_mensual=y_mensual,
        optimizer=opt,
        costo_bps=config.COSTO_BPS
    )

    # Ejecutar backtest con rebalanceo trimestral y costos de transacción por modelo
    ret_bl = bt.ejecutar_backtest(
        modelo='BL', freq_meses=config.FREQ_REBALANCEO,
        ventana_meses=config.VENTANA_EST_MESES, P=P, Q=Q
    )
    ret_rp = bt.ejecutar_backtest(
        modelo='RP', freq_meses=config.FREQ_REBALANCEO,
        ventana_meses=config.VENTANA_EST_MESES
    )
    ret_min = bt.ejecutar_backtest(
        modelo='MinRisk', freq_meses=config.FREQ_REBALANCEO,
        ventana_meses=config.VENTANA_EST_MESES
    )
    ret_ew = bt.calcular_equal_weight(ventana_meses=config.VENTANA_EST_MESES)

    # =========================================================================
    # PASO 6: REPORTES DE DESEMPEÑO Y SECURITY MARKET LINE (SML)
    # =========================================================================
    print("6. Generando reportes finales y Security Market Line (SML)...")
    estrategias = {
        'Black_Litterman': ret_bl,
        'Risk_Parity': ret_rp,
        'Min_Risk': ret_min,
        'Equal_Weight': ret_ew
    }
    reporte = PerformanceReporter(
        estrategias=estrategias,
        benchmark=spy_diario,
        rf_anual=config.RF_ANUAL,
        output_dir=config.OUTPUT_DIR
    )
    reporte.generar_reporte_completo(y_diario=y_diario, pesos_modelos=tabla_pesos)

    # =========================================================================
    # PASO 7: DIAGNÓSTICO FUNDAMENTAL DE SOLVENCIA (ALTMAN Z-SCORE)
    # =========================================================================
    df_fund = data.obtener_datos_fundamentales()
    df_zscore = diag.analizar_altman_zscore(df_fund)
    print("\n7. Diagnóstico Fundamental - Altman Z-Score:")
    print(df_zscore[['Altman_Z_Score', 'Clasificacion_Solvencia']])
    diag.graficar_altman_zscore(df_zscore)

    # =========================================================================
    # PASO 8: MAPA VISUAL DE RIESGO VS. RETORNO DEL UNIVERSO
    # =========================================================================
    print("\n8. Dibujando gráfica Retorno-Riesgo...")
    diag.graficar_riesgo_retorno()

    # =========================================================================
    # PASO 9: TABLEROS TÁCTICOS DE ENTRADA PARA LOS 4 MODELOS OPTIMIZADOS
    # =========================================================================
    print("\n9. Evaluando Timing e Indicadores Técnicos de Entrada para los 4 modelos...")
    # Descargar 14 meses de datos OHLCV para cubrir SMA200 (200 ruedas), ATR y OBV
    ohlc = yf.download(
        config.TICKERS + [config.BENCHMARK],
        period="14mo",
        auto_adjust=True,
        progress=False
    )

    advisor = TacticalTradeAdvisor(capital_total=100_000.0, riesgo_por_trade=0.01)
    cuadro_indicadores, cuadro_estrategias = pd.DataFrame(), pd.DataFrame()

    # Generar cuadros de decisión y tableros visuales para cada modelo de optimización
    for nombre_modelo in ['Max_Sharpe', 'Min_Risk', 'Risk_Parity', 'Black_Litterman']:
        c_ind, c_est = advisor.generar_cuadros_decision(
            precios_close=ohlc['Close'][config.TICKERS],
            precios_high=ohlc['High'][config.TICKERS],
            precios_low=ohlc['Low'][config.TICKERS],
            precios_volume=ohlc['Volume'][config.TICKERS],  # Activa flujo real OBV
            spy_close=ohlc['Close'][config.BENCHMARK],
            pesos_framework=tabla_pesos[nombre_modelo]
        )
        advisor.graficar_tablero_decision(
            cuadro_indicadores=c_ind,
            cuadro_estrategias=c_est,
            pesos_modelo=tabla_pesos[nombre_modelo],
            nombre_modelo=nombre_modelo,
            output_dir=config.OUTPUT_DIR
        )

        # Conservar los cuadros de Black-Litterman como reporte principal en consola y Excel
        if nombre_modelo == 'Black_Litterman':
            cuadro_indicadores, cuadro_estrategias = c_ind, c_est

    print("\n--- CUADRO 1: INDICADORES TÉCNICOS Y CONVENIENCIA DE COMPRA (BLACK-LITTERMAN) ---")
    print(cuadro_indicadores.to_string(index=False))

    print("\n--- CUADRO 2: ESTRATEGIAS DE ENTRADA (CRUCE DE MEDIAS, RUPTURA 20D, MACD) ---")
    print(cuadro_estrategias.to_string(index=False))

    # Exportar los cuadros tácticos principales a Excel
    ruta_excel_trader = os.path.join(config.OUTPUT_DIR, "tablero_decision_trader.xlsx")
    with pd.ExcelWriter(ruta_excel_trader, engine="openpyxl") as writer:
        cuadro_indicadores.to_excel(writer, sheet_name="Indicadores_y_Veredicto", index=False)
        cuadro_estrategias.to_excel(writer, sheet_name="Estrategias_Entrada", index=False)

    print(f"\nProceso completado con éxito. Entregables guardados en: '{config.OUTPUT_DIR}/'")


if __name__ == "__main__":
    if "--ui" in sys.argv:
        ruta_app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
        print("\n🚀 Abriendo interfaz web interactiva en el navegador...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", ruta_app])
    else:
        main()