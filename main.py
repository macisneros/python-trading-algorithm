import warnings
import pandas as pd
import config
from data_handler import DataHandler
from risk_diagnostics import RiskDiagnostics
from portfolio_optimizer import PortfolioOptimizer
from backtest_engine import BacktestEngine
from performance_reporter import PerformanceReporter

warnings.filterwarnings("ignore", category=UserWarning)

def construir_views_bl(tickers: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye dinámicamente las matrices P y Q usando nombres de tickers."""
    views = [
        ({'NVDA': 1.0}, 0.18 / 12),  # Opinión 1: NVDA rendirá 18% anual
        ({'MSFT': 1.0}, 0.14 / 12),  # Opinión 2: MSFT rendirá 14% anual
        ({'AMD': 1.0, 'QCOM': -1.0}, 0.05 / 12)  # Opinión 3: AMD superará a QCOM en 5% anual
    ]
    filas_p, valores_q = [], []
    for mapa_activos, retorno_q in views:
        fila = [mapa_activos.get(t, 0.0) for t in tickers]
        filas_p.append(fila)
        valores_q.append(retorno_q)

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
    diag.analizar_volatilidad_movil(ticker='NVDA', ventana=config.VENTANA_VOL_DIAS)
    diag.graficar_correlaciones_y_clusters()
    diag.analizar_regresion_mercado(spy_diario)
    diag.analizar_incertidumbre_estimacion()
    df_cov_diag = diag.diagnosticar_matriz_covarianza(ventana_meses=config.VENTANA_EST_MESES)
    print("\nDiagnóstico de Matriz de Covarianza:")
    print(df_cov_diag)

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

    print("\n8. Dibujar grafica Retorno-Riesgo")
    diagnostics = RiskDiagnostics(y_diario=y_diario, y_mensual=y_mensual, output_dir=config.OUTPUT_DIR)
    diagnostics.graficar_riesgo_retorno()

    print(f"\nProceso completado con éxito. Entregables guardados en: '{config.OUTPUT_DIR}/'")

if __name__ == "__main__":
    main()
