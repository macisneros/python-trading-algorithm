import os
import sys
import time
import inspect
import warnings
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

# Backend no-interactivo obligatorio antes de importar matplotlib/seaborn en procesos paralelos
import matplotlib
matplotlib.use("Agg")

import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore", category=UserWarning, module="cvxpy")

import config
from data_handler import DataHandler
from risk_diagnostics import RiskDiagnostics
from portfolio_optimizer import PortfolioOptimizer
from backtest_engine import BacktestEngine
from performance_reporter import PerformanceReporter
from tactical_trade_advisor import TacticalTradeAdvisor


def _worker_opt_consola(args):
    """Ejecuta la optimización estática y exporta sus gráficos/Excel en un núcleo independiente."""
    import matplotlib
    matplotlib.use("Agg")
    y_m, rf_mensual, output_dir, p_df, q_df = args
    opt = PortfolioOptimizer(y_mensual=y_m, rf_mensual=rf_mensual, output_dir=output_dir)
    return opt.comparar_y_exportar_modelos(P=p_df, Q=q_df)


def _worker_bt_consola(args):
    """Ejecuta un backtest rolling-window en un núcleo independiente."""
    modelo, y_d, y_m, rf_mensual, output_dir, costo_bps, freq_meses, p_df, q_df = args
    opt = PortfolioOptimizer(y_mensual=y_m, rf_mensual=rf_mensual, output_dir=output_dir)
    bt = BacktestEngine(y_diario=y_d, y_mensual=y_m, optimizer=opt, costo_bps=costo_bps)
    if modelo == "Equal Weight":
        serie = bt.calcular_equal_weight(freq_meses=freq_meses)
    elif modelo == "BL":
        serie = bt.ejecutar_backtest(modelo="BL", freq_meses=freq_meses, P=p_df, Q=q_df)
    else:
        serie = bt.ejecutar_backtest(modelo=modelo, freq_meses=freq_meses)
    return serie, bt.resumen_costos


def _construir_views_default(tickers: list[str]):
    """Construye matrices P y Q para Black-Litterman según los tickers activos."""
    views_base = [
        {"tipo": "Absoluto", "activo_1": "NVDA", "activo_2": "-", "retorno": 18.0},
        {"tipo": "Absoluto", "activo_1": "MSFT", "activo_2": "-", "retorno": 14.0},
        {"tipo": "Relativo", "activo_1": "AMD", "activo_2": "QCOM", "retorno": 5.0},
    ]
    views_validas = [
        v for v in views_base
        if v["activo_1"] in tickers and (v["tipo"] == "Absoluto" or v["activo_2"] in tickers)
    ]
    if not views_validas:
        return None, None

    filas_p, valores_q = [], []
    for v in views_validas:
        fila = {t: 0.0 for t in tickers}
        fila[v["activo_1"]] = 1.0
        if v["tipo"] == "Relativo":
            fila[v["activo_2"]] = -1.0
        filas_p.append([fila[t] for t in tickers])
        valores_q.append((v["retorno"] / 100.0) / 12.0)

    P = pd.DataFrame(filas_p, columns=tickers)
    Q = pd.DataFrame(valores_q)
    return P, Q


def _ejecutar_todos_metodos_diagnostico(diag: RiskDiagnostics, spy_diario: pd.Series):
    """Ejecuta todos los métodos de generación de gráficos y tablas de RiskDiagnostics."""
    metodos_ya_llamados = set()

    # 1. Priorizar métodos orquestadores si existen
    for nombre_orq in ["generar_todos_graficos", "ejecutar_diagnostico_completo", "generar_reporte"]:
        if hasattr(diag, nombre_orq):
            fn = getattr(diag, nombre_orq)
            sig = inspect.signature(fn).parameters
            kwargs = {}
            if "abrir_navegador" in sig:
                kwargs["abrir_navegador"] = False
            if "benchmark" in sig:
                kwargs["benchmark"] = spy_diario
            if "spy_diario" in sig:
                kwargs["spy_diario"] = spy_diario
            fn(**kwargs)
            metodos_ya_llamados.add(nombre_orq)

    # 2. Ejecutar cualquier otro método público de gráficos/diagnóstico/exportación que no haya corrido
    for nombre_metodo, fn in inspect.getmembers(diag, predicate=inspect.ismethod):
        if nombre_metodo.startswith("_") or nombre_metodo in metodos_ya_llamados:
            continue
        if any(pref in nombre_metodo for pref in ["graficar_", "diagnosticar_", "exportar_", "analizar_", "calcular_"]):
            try:
                sig = inspect.signature(fn).parameters
                kwargs = {}
                if "abrir_navegador" in sig:
                    kwargs["abrir_navegador"] = False
                if "ventana_meses" in sig:
                    kwargs["ventana_meses"] = None
                if "benchmark" in sig:
                    kwargs["benchmark"] = spy_diario
                if "spy_diario" in sig:
                    kwargs["spy_diario"] = spy_diario
                # Solo llamar si no tiene parámetros obligatorios sin valor por defecto
                obligatorios = [
                    p for p in sig.values()
                    if p.default is inspect.Parameter.empty and p.name not in kwargs
                ]
                if not obligatorios:
                    res = fn(**kwargs)
                    # Si devuelve DataFrame de covarianza, exportarlo también a Excel/CSV si no existe
                    if nombre_metodo == "diagnosticar_matriz_covarianza" and isinstance(res, pd.DataFrame):
                        res.to_excel(os.path.join(config.OUTPUT_DIR, "diagnostico_covarianza.xlsx"))
            except Exception as e:
                print(f"      ⚠️ Aviso en RiskDiagnostics.{nombre_metodo}: {e}")


def main():
    t_inicio = time.perf_counter()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    print("\n" + "=" * 65)
    print("📈 PIPELINE CUANTITATIVO DE PORTAFOLIOS (PARALELO + SALIDAS COMPLETAS)")
    print("=" * 65)

    # 1. Descarga de datos históricos
    print(f"\n[1/4] Descargando datos históricos desde {config.START_DATE}...")
    dh = DataHandler(tickers=config.TICKERS, benchmark=config.BENCHMARK, start_date=config.START_DATE)
    y_diario, spy_diario = dh.obtener_retornos_diarios()
    y_mensual = dh.obtener_retornos_mensuales()
    tickers_validos = list(y_mensual.columns)
    t_datos = time.perf_counter()
    print(f"      ✔ Datos listos ({len(tickers_validos)} activos) en {t_datos - t_inicio:.2f}s")

    # 2. Cómputo pesado en PARALELO (Optimización + Backtests + Descarga OHLCV Táctica)
    print("\n[2/4] Ejecutando optimización y backtesting en paralelo multi-núcleo...")
    P, Q = _construir_views_default(tickers_validos)
    freq_reb_meses = 3

    tareas_bt = {"Risk Parity": "RP", "Min Risk": "MinRisk", "Equal Weight": "Equal Weight"}
    if P is not None and Q is not None:
        tareas_bt["Black-Litterman"] = "BL"

    paquetes_bt = {
        etiqueta: (cod, y_diario, y_mensual, config.RF_MENSUAL, config.OUTPUT_DIR, config.COSTO_BPS, freq_reb_meses, P, Q)
        for etiqueta, cod in tareas_bt.items()
    }

    estrategias = {}
    resumen_costos = {}

    with ThreadPoolExecutor(max_workers=2) as io_exec:
        futuro_ohlc = io_exec.submit(
            yf.download, tickers_validos + [config.BENCHMARK],
            period="14mo", auto_adjust=True, progress=False, threads=False
        )

        try:
            with ProcessPoolExecutor(max_workers=5) as cpu_exec:
                futuro_opt = cpu_exec.submit(
                    _worker_opt_consola, (y_mensual, config.RF_MENSUAL, config.OUTPUT_DIR, P, Q)
                )
                futuros_bt = {etq: cpu_exec.submit(_worker_bt_consola, pkg) for etq, pkg in paquetes_bt.items()}

                df_pesos = futuro_opt.result()
                for etq, fut in futuros_bt.items():
                    serie_ret, costos_proc = fut.result()
                    estrategias[etq] = serie_ret
                    if costos_proc:
                        resumen_costos.update(costos_proc)
        except Exception as e:
            print(f"      ⚠️ Fallback a hilos ({e})...")
            with ThreadPoolExecutor(max_workers=5) as fallback_exec:
                futuro_opt = fallback_exec.submit(
                    _worker_opt_consola, (y_mensual, config.RF_MENSUAL, config.OUTPUT_DIR, P, Q)
                )
                futuros_bt = {etq: fallback_exec.submit(_worker_bt_consola, pkg) for etq, pkg in paquetes_bt.items()}

                df_pesos = futuro_opt.result()
                for etq, fut in futuros_bt.items():
                    serie_ret, costos_hilo = fut.result()
                    estrategias[etq] = serie_ret
                    if costos_hilo:
                        resumen_costos.update(costos_hilo)

        ohlc = futuro_ohlc.result()

    t_paralelo = time.perf_counter()
    print(f"      ✔ Optimización + {len(estrategias)} Backtests + OHLCV completados en {t_paralelo - t_datos:.2f}s")
    print("\n--- Asignación de Pesos Óptimos (%) ---")
    print((df_pesos * 100).round(2))

    # 3. Diagnósticos de Riesgo y Reporte Performance Completos
    print("\n[3/4] Exportando diagnósticos estadísticos y reporte de performance...")
    diag = RiskDiagnostics(y_diario=y_diario, y_mensual=y_mensual, output_dir=config.OUTPUT_DIR)
    _ejecutar_todos_metodos_diagnostico(diag, spy_diario)

    rep = PerformanceReporter(
        estrategias=estrategias, benchmark=spy_diario,
        rf_anual=config.RF_ANUAL, output_dir=config.OUTPUT_DIR
    )
    rep.generar_reporte_completo()

    if resumen_costos:
        pd.DataFrame(resumen_costos).T.to_excel(
            os.path.join(config.OUTPUT_DIR, "resumen_costos_turnover.xlsx")
        )

    t_reportes = time.perf_counter()
    print(f"      ✔ Reportes y gráficos exportados en {t_reportes - t_paralelo:.2f}s")

    # 4. Mesa Táctica & Ejecución para TODOS los modelos optimizados
    print("\n[4/4] Generando tableros tácticos para todos los modelos...")
    advisor = TacticalTradeAdvisor(capital_total=100000, riesgo_por_trade=0.01)

    for modelo_nombre in df_pesos.columns:
        cuadro_ind, cuadro_est = advisor.generar_cuadros_decision(
            precios_close=ohlc["Close"][tickers_validos],
            precios_high=ohlc["High"][tickers_validos],
            precios_low=ohlc["Low"][tickers_validos],
            precios_volume=ohlc["Volume"][tickers_validos],
            spy_close=ohlc["Close"][config.BENCHMARK],
            pesos_framework=df_pesos[modelo_nombre]
        )
        advisor.graficar_tablero_decision(
            cuadro_indicadores=cuadro_ind,
            cuadro_estrategias=cuadro_est,
            pesos_modelo=df_pesos[modelo_nombre],
            nombre_modelo=modelo_nombre,
            output_dir=config.OUTPUT_DIR
        )
        print(f"      ✔ Tablero táctico generado: {modelo_nombre}")

    t_fin = time.perf_counter()
    print("\n" + "=" * 65)
    print(f"✅ PROCESO COMPLETO FINALIZADO EN {t_fin - t_inicio:.2f}s")
    print(f"📂 Resultados guardados en: {os.path.abspath(config.OUTPUT_DIR)}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    if "--ui" in sys.argv:
        ruta_app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "app.py")
        print("\n🚀 Abriendo interfaz web interactiva en el navegador...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", ruta_app])
    else:
        main()