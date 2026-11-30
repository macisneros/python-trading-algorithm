
import os
import warnings
import pandas as pd
import yfinance as yf
import config
from data_handler import DataHandler
from risk_diagnostics import RiskDiagnostics
from portfolio_optimizer import PortfolioOptimizer
from backtest_engine import BacktestEngine
from performance_reporter import PerformanceReporter
from tactical_trade_advisor import TacticalTradeAdvisor  # <--- NUEVO IMPORT

warnings.filterwarnings("ignore", category=UserWarning)

# Configurar consola de PyCharm para que los cuadros no se corten ni salten de línea
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)


def construir_views_bl(tickers: list, views_config: list = config.BL_VIEWS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye dinámicamente las matrices P y Q a partir de config.BL_VIEWS."""
    filas_p, valores_q = [], []

    for view in views_config:
        mapa_activos = view['activos']
        fila = [mapa_activos.get(t, 0.0) for t in tickers]
        filas_p.append(fila)
        # Escalamos a frecuencia mensual para coincidir con y_mensual
        valores_q.append(view['retorno_anual'] / 12)

    P = pd.DataFrame(filas_p, columns=tickers)
    Q = pd.DataFrame(valores_q)
    return P, Q


def main():
    print("1. Descargando datos históricos...")
    data = DataHandler(config.TICKERS, config.BENCHMARK, config.START_DATE)
    y_diario, spy_diario = data.obtener_retornos_diarios()
    y_mensual = data.obtener_retornos_mensuales()

    print("2. Ejecutando diagnósticos estadísticos, de mercado y covarianza...")
    diag = RiskDiagnostics(y_diario, y_mensual, output_dir=config.OUTPUT_DIR)
    diag.analizar_volatilidad_movil(ventana=config.VENTANA_VOL_DIAS)
    diag.graficar_correlaciones_y_clusters()
    df_reg = diag.analizar_regresion_mercado(spy_diario)
    diag.graficar_beta_y_r2(df_reg)

    # Capturas el DataFrame que retorna y lo graficas inmediatamente:
    df_incertidumbre = diag.analizar_incertidumbre_estimacion()
    diag.graficar_incertidumbre_y_no_normalidad(df_incertidumbre)

    diag.graficar_histogramas_retornos()
    df_cov_diag = diag.diagnosticar_matriz_covarianza(ventana_meses=config.VENTANA_EST_MESES)
    print("\nDiagnóstico de Matriz de Covarianza:")
    print(df_cov_diag)

    desc_diario, desc_mensual = diag.exportar_estadisticas_descriptivas()
    print("\nEstadísticas Descriptivas Mensuales (Media, Desv. Estándar y Cuartiles):")
    print(desc_mensual[
              ['Media', 'Desv_Estandar', 'Cuartil_1_(25%)', 'Mediana_Q2_(50%)', 'Cuartil_3_(75%)', 'Retorno_Anualizado',
               'Volatilidad_Anualizada']].round(4))

    print("\n3. Optimizando carteras y ejecutando validaciones de Benninga (Cap. 8 y 9)...")
    P, Q = construir_views_bl(config.TICKERS)
    opt = PortfolioOptimizer(
        y_mensual,
        rf_mensual=config.RF_MENSUAL,
        emrp_mensual=config.EMRP_MENSUAL,
        method_cov='ledoit',
        output_dir=config.OUTPUT_DIR
    )
    tabla_pesos = opt.comparar_y_exportar_modelos(P, Q)
    print("\nPesos Óptimos Estáticos (%):")
    print((tabla_pesos * 100).round(2))

    # Validación Cap. 9: Auditoría de Eficiencia Media-Varianza y Portafolio Zero-Beta
    df_audit = opt.auditar_eficiencia_mv(tabla_pesos)
    print("\nAuditoría de Eficiencia Media-Varianza (Benninga Proposiciones 3-4):")
    print(df_audit)

    w_tangente_irrestricto = opt.resolver_envolvente_analitica(constante_c_anual=config.RF_ANUAL)
    zb_info = opt.calcular_portafolio_zero_beta(w_tangente_irrestricto)
    print(
        f"\nPortafolio Zero-Beta (Black 1972) -> Tasa libre de riesgo implícita: {zb_info['retorno_implicito_rf_anual (%)']}% "
        f"(Covarianza con Tangente: {zb_info['covarianza_con_P']})")

    print("\n4. Evaluando candidatos externos con Portfolio Improvement Rule...")
    df_mejora = diag.evaluar_mejora_portafolio(
        pesos_base=tabla_pesos['Black_Litterman'],
        tickers_candidatos=config.CANDIDATOS_EXTERNOS,
        start_date=config.START_DATE,
        rf_anual=config.RF_ANUAL
    )
    print(df_mejora)
    diag.graficar_mejora_portafolio(df_mejora)

    print("\n5. Ejecutando Backtesting Out-of-Sample...")
    bt = BacktestEngine(
        y_diario=y_diario,
        y_mensual=y_mensual,
        optimizer=opt,
        costo_bps=config.COSTO_BPS
    )
    ret_bl = bt.ejecutar_backtest(modelo='BL', freq_meses=config.FREQ_REBALANCEO,
                                  ventana_meses=config.VENTANA_EST_MESES, P=P, Q=Q)
    ret_rp = bt.ejecutar_backtest(modelo='RP', freq_meses=config.FREQ_REBALANCEO,
                                  ventana_meses=config.VENTANA_EST_MESES)
    ret_min = bt.ejecutar_backtest(modelo='MinRisk', freq_meses=config.FREQ_REBALANCEO,
                                   ventana_meses=config.VENTANA_EST_MESES)
    ret_ew = bt.calcular_equal_weight(ventana_meses=config.VENTANA_EST_MESES)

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

    # Diagnóstico Fundamental: Altman Z-Score
    df_fund = data.obtener_datos_fundamentales()
    df_zscore = diag.analizar_altman_zscore(df_fund)
    print("\n7. Diagnóstico Fundamental - Altman Z-Score:")
    print(df_zscore[['Altman_Z_Score', 'Clasificacion_Solvencia']])
    diag.graficar_altman_zscore(df_zscore)

    print("\n8. Dibujar grafica Retorno-Riesgo")
    diagnostics = RiskDiagnostics(y_diario=y_diario, y_mensual=y_mensual, output_dir=config.OUTPUT_DIR)
    diagnostics.graficar_riesgo_retorno()

    # =========================================================================
    # NUEVO PASO 9: TABLEROS TÁCTICOS DE ENTRADA E INDICADORES PARA EL TRADER
    # =========================================================================
    print("\n9. Evaluando Timing e Indicadores Técnicos de Entrada...")
    # Descargamos los últimos 14 meses de OHLC para calcular SMA200, ATR y rupturas
    ohlc = yf.download(config.TICKERS + [config.BENCHMARK], period="14mo", auto_adjust=True, progress=False)

    advisor = TacticalTradeAdvisor(capital_total=100_000.0, riesgo_por_trade=0.01)
    cuadro_indicadores, cuadro_estrategias = advisor.generar_cuadros_decision(
        precios_close=ohlc['Close'][config.TICKERS],
        precios_high=ohlc['High'][config.TICKERS],
        precios_low=ohlc['Low'][config.TICKERS],
        precios_volume=ohlc['Volume'][config.TICKERS],  # <--- Activa OBV real
        spy_close=ohlc['Close'][config.BENCHMARK],
        pesos_framework=tabla_pesos['Black_Litterman']
    )

    print("\n--- CUADRO 1: INDICADORES TÉCNICOS Y CONVENIENCIA DE COMPRA ---")
    print(cuadro_indicadores.to_string(index=False))

    print("\n--- CUADRO 2: ESTRATEGIAS DE ENTRADA (CRUCE DE MEDIAS, RUPTURA 20D, MACD) ---")
    print(cuadro_estrategias.to_string(index=False))

    # Exportar ambos cuadros a Excel dentro de tu carpeta outputs/
    ruta_excel_trader = os.path.join(config.OUTPUT_DIR, "tablero_decision_trader.xlsx")
    with pd.ExcelWriter(ruta_excel_trader, engine="openpyxl") as writer:
        cuadro_indicadores.to_excel(writer, sheet_name="Indicadores_y_Veredicto", index=False)
        cuadro_estrategias.to_excel(writer, sheet_name="Estrategias_Entrada", index=False)

    print(f"\nProceso completado con éxito. Entregables guardados en: '{config.OUTPUT_DIR}/'")

# =========================================================================
    # PASO 9: TABLEROS TÁCTICOS DE ENTRADA PARA LAS 4 OPTIMIZACIONES
    # =========================================================================
    print("\n9. Evaluando Timing e Indicadores Técnicos de Entrada para los 4 modelos...")
    ohlc = yf.download(config.TICKERS + [config.BENCHMARK], period="14mo", auto_adjust=True, progress=False)

    advisor = TacticalTradeAdvisor(capital_total=100_000.0, riesgo_por_trade=0.01)

    for nombre_modelo in ['Max_Sharpe', 'Min_Risk', 'Risk_Parity', 'Black_Litterman']:
        c_ind, c_est = advisor.generar_cuadros_decision(
            precios_close=ohlc['Close'][config.TICKERS],
            precios_high=ohlc['High'][config.TICKERS],
            precios_low=ohlc['Low'][config.TICKERS],
            precios_volume=ohlc['Volume'][config.TICKERS],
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

        # Mantener impresión en consola y Excel principal con Black-Litterman
        if nombre_modelo == 'Black_Litterman':
            cuadro_indicadores, cuadro_estrategias = c_ind, c_est

    print("\n--- CUADRO 1: INDICADORES TÉCNICOS Y CONVENIENCIA DE COMPRA (BLACK-LITTERMAN) ---")
    print(cuadro_indicadores.to_string(index=False))

    print("\n--- CUADRO 2: ESTRATEGIAS DE ENTRADA (CRUCE DE MEDIAS, RUPTURA 20D, MACD) ---")
    print(cuadro_estrategias.to_string(index=False))

    ruta_excel_trader = os.path.join(config.OUTPUT_DIR, "tablero_decision_trader.xlsx")
    with pd.ExcelWriter(ruta_excel_trader, engine="openpyxl") as writer:
        cuadro_indicadores.to_excel(writer, sheet_name="Indicadores_y_Veredicto", index=False)
        cuadro_estrategias.to_excel(writer, sheet_name="Estrategias_Entrada", index=False)

if __name__ == "__main__":
    main()