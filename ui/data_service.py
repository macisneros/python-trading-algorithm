import os
import sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import streamlit as st
import yfinance as yf

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from data_handler import DataHandler
from risk_diagnostics import RiskDiagnostics
from portfolio_optimizer import PortfolioOptimizer
from backtest_engine import BacktestEngine


def _worker_backtest(args):
    """Worker concurrente para cada estrategia de backtesting."""
    nombre_modelo, y_d, y_m, rf_mensual, output_dir, costo_bps_val, freq_reb_val, p_df, q_df = args
    opt_proc = PortfolioOptimizer(y_mensual=y_m, rf_mensual=rf_mensual, output_dir=output_dir)
    bt_proc = BacktestEngine(y_diario=y_d, y_mensual=y_m, optimizer=opt_proc, costo_bps=costo_bps_val)
    if nombre_modelo == "Equal Weight":
        serie = bt_proc.calcular_equal_weight(freq_meses=freq_reb_val)
    elif nombre_modelo == "BL":
        serie = bt_proc.ejecutar_backtest(modelo="BL", freq_meses=freq_reb_val, P=p_df, Q=q_df)
    else:
        serie = bt_proc.ejecutar_backtest(modelo=nombre_modelo, freq_meses=freq_reb_val)
    return serie, bt_proc.resumen_costos


def _worker_optimizacion(args):
    """Worker concurrente para la optimización estática (Tab 2)."""
    y_m, rf_mensual, output_dir, p_df, q_df = args
    opt_proc = PortfolioOptimizer(y_mensual=y_m, rf_mensual=rf_mensual, output_dir=output_dir)
    return opt_proc.comparar_y_exportar_modelos(P=p_df, Q=q_df)


class UIDataService:
    """Gestiona descargas incrementales en Yahoo Finance y cómputo paralelo ligero."""

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner=False)
    def _descargar_lote_mercado(tickers_nuevos_tuple: tuple, benchmark: str, start: str):
        dh = DataHandler(tickers=list(tickers_nuevos_tuple), benchmark=benchmark, start_date=str(start))
        y_d, spy_d = dh.obtener_retornos_diarios()
        y_m = dh.obtener_retornos_mensuales()
        return y_d, spy_d, y_m

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner=False)
    def _descargar_lote_candidatos(cands_nuevos_tuple: tuple, start: str):
        dh_cand = DataHandler(tickers=list(cands_nuevos_tuple), benchmark=config.BENCHMARK, start_date=str(start))
        return dh_cand.obtener_retornos_mensuales()

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner=False)
    def _descargar_lote_ohlc(tickers_nuevos_tuple: tuple):
        tickers_list = list(tickers_nuevos_tuple)
        df = yf.download(
            tickers_list,
            period="14mo",
            auto_adjust=True,
            progress=False,
            threads=False
        )
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_product([df.columns, tickers_list])
        return df

    @classmethod
    def sincronizar_datos_mercado(cls, tickers_sel: list[str], benchmark: str, start_date):
        start_str = str(start_date)
        store = st.session_state.get("market_data_store")

        if store is None or store.get("start_str") != start_str or store.get("benchmark") != benchmark:
            store = {
                "start_str": start_str,
                "benchmark": benchmark,
                "y_diario": pd.DataFrame(),
                "y_mensual": pd.DataFrame(),
                "spy_diario": pd.Series(dtype=float),
            }

        actuales_set = set(store["y_mensual"].columns)
        solicitados_set = set(tickers_sel)

        nuevos = [t for t in tickers_sel if t not in actuales_set]
        retirados = [t for t in actuales_set if t not in solicitados_set]

        if nuevos:
            with st.spinner(f"Descargando información: {', '.join(nuevos)}..."):
                y_d_new, spy_d_new, y_m_new = cls._descargar_lote_mercado(tuple(nuevos), benchmark, start_str)

            if store["spy_diario"].empty:
                store["spy_diario"] = spy_d_new

            if store["y_diario"].empty:
                store["y_diario"] = y_d_new
            else:
                cols_add_d = [c for c in y_d_new.columns if c not in store["y_diario"].columns]
                if cols_add_d:
                    store["y_diario"] = pd.concat([store["y_diario"], y_d_new[cols_add_d]], axis=1).dropna(how="all")

            if store["y_mensual"].empty:
                store["y_mensual"] = y_m_new
            else:
                cols_add_m = [c for c in y_m_new.columns if c not in store["y_mensual"].columns]
                if cols_add_m:
                    store["y_mensual"] = pd.concat([store["y_mensual"], y_m_new[cols_add_m]], axis=1).dropna(how="all")

        if retirados:
            cols_mantener_d = [c for c in store["y_diario"].columns if c not in retirados]
            cols_mantener_m = [c for c in store["y_mensual"].columns if c not in retirados]
            store["y_diario"] = store["y_diario"][cols_mantener_d]
            store["y_mensual"] = store["y_mensual"][cols_mantener_m]

        orden_d = [t for t in tickers_sel if t in store["y_diario"].columns]
        orden_m = [t for t in tickers_sel if t in store["y_mensual"].columns]
        store["y_diario"] = store["y_diario"][orden_d]
        store["y_mensual"] = store["y_mensual"][orden_m]

        st.session_state["market_data_store"] = store
        return store["y_diario"], store["spy_diario"], store["y_mensual"]

    @classmethod
    def sincronizar_retornos_candidatos(cls, candidatos_sel: list[str], start_date):
        start_str = str(start_date)
        store = st.session_state.get("candidatos_data_store")

        if store is None or store.get("start_str") != start_str:
            store = {"start_str": start_str, "y_mensual": pd.DataFrame()}

        actuales_set = set(store["y_mensual"].columns)
        solicitados_set = set(candidatos_sel)

        nuevos = [c for c in candidatos_sel if c not in actuales_set]
        retirados = [c for c in actuales_set if c not in solicitados_set]

        if nuevos:
            with st.spinner(f"Buscando información de: {', '.join(nuevos)}..."):
                y_m_new = cls._descargar_lote_candidatos(tuple(nuevos), start_str)
            if store["y_mensual"].empty:
                store["y_mensual"] = y_m_new
            else:
                cols_add = [c for c in y_m_new.columns if c not in store["y_mensual"].columns]
                if cols_add:
                    store["y_mensual"] = pd.concat([store["y_mensual"], y_m_new[cols_add]], axis=1).dropna(how="all")

        if retirados:
            cols_keep = [c for c in store["y_mensual"].columns if c not in retirados]
            store["y_mensual"] = store["y_mensual"][cols_keep]

        orden_c = [c for c in candidatos_sel if c in store["y_mensual"].columns]
        store["y_mensual"] = store["y_mensual"][orden_c]
        st.session_state["candidatos_data_store"] = store
        return store["y_mensual"]

    @classmethod
    def sincronizar_ohlc_tactico(cls, tickers_sel: list[str], benchmark: str):
        store = st.session_state.get("ohlc_data_store")
        requeridos = list(dict.fromkeys(list(tickers_sel) + [benchmark]))

        if store is None or store.get("benchmark") != benchmark or store.get("df") is None:
            df_init = cls._descargar_lote_ohlc(tuple(requeridos))
            store = {"benchmark": benchmark, "tickers": set(requeridos), "df": df_init}
            st.session_state["ohlc_data_store"] = store
            return df_init

        actuales_set = store["tickers"]
        solicitados_set = set(requeridos)

        nuevos = [t for t in requeridos if t not in actuales_set]
        retirados = [t for t in actuales_set if t not in solicitados_set and t != benchmark]

        df_actual = store["df"]

        if nuevos:
            df_new = cls._descargar_lote_ohlc(tuple(nuevos))
            if not isinstance(df_new.columns, pd.MultiIndex):
                df_new.columns = pd.MultiIndex.from_product([df_new.columns, nuevos])
            if not isinstance(df_actual.columns, pd.MultiIndex):
                prev_t = list(actuales_set)
                df_actual.columns = pd.MultiIndex.from_product([df_actual.columns, prev_t])
            df_actual = pd.concat([df_actual, df_new], axis=1)
            df_actual = df_actual.loc[:, ~df_actual.columns.duplicated()]

        if retirados and isinstance(df_actual.columns, pd.MultiIndex):
            mask_keep = ~df_actual.columns.get_level_values(1).isin(retirados)
            df_actual = df_actual.loc[:, mask_keep]

        store["tickers"] = solicitados_set
        store["df"] = df_actual
        st.session_state["ohlc_data_store"] = store
        return df_actual

    @classmethod
    def cargar_ohlc_tactico(cls, tickers_tuple: tuple, benchmark: str):
        return cls.sincronizar_ohlc_tactico(list(tickers_tuple), benchmark)

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner="Calculando diagnósticos y gráficos estadísticos...")
    def generar_diagnosticos_cacheados(
            tickers_tuple: tuple, start_str: str, _y_d, _y_m, _spy_d, output_dir: str
    ):
        diag_local = RiskDiagnostics(y_diario=_y_d, y_mensual=_y_m, output_dir=output_dir)
        errores_diag = {}

        try:
            res_completo = diag_local.ejecutar_diagnostico_completo(
                benchmark_diario=_spy_d,
                modo_rapido_ui=True
            )
            df_cov = res_completo.get("covarianza", diag_local.diagnosticar_matriz_covarianza(ventana_meses=None))
            return df_cov, errores_diag
        except Exception as e:
            errores_diag["ejecutar_diagnostico_completo"] = str(e)

        df_cov = diag_local.diagnosticar_matriz_covarianza(ventana_meses=None)
        return df_cov, errores_diag

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner="Ejecutando modelos y backtesting...")
    def ejecutar_todo_en_paralelo(
            tickers_tuple: tuple, start_str: str, costo_bps_val: int, freq_reb_val: int, views_key: tuple,
            _y_d, _y_m, rf_mensual: float, output_dir: str, _p_df, _q_df
    ):
        tareas_bt = {"Risk Parity": "RP", "Min Risk": "MinRisk", "Equal Weight": "Equal Weight"}
        if _p_df is not None and _q_df is not None:
            tareas_bt["Black-Litterman"] = "BL"

        paquetes_bt = {
            etiqueta: (cod, _y_d, _y_m, rf_mensual, output_dir, costo_bps_val, freq_reb_val, _p_df, _q_df)
            for etiqueta, cod in tareas_bt.items()
        }

        estrategias_res, costos_res = {}, {}

        # ThreadPoolExecutor evita el overhead de spawn (re-importar numpy/cvxpy/riskfolio)
        # mientras las rutinas C/Fortran de scipy/cvxpy liberan el GIL en paralelo.
        with ThreadPoolExecutor(max_workers=5) as exec_pool:
            futuro_opt = exec_pool.submit(_worker_optimizacion, (_y_m, rf_mensual, output_dir, _p_df, _q_df))
            futuros_bt = {etq: exec_pool.submit(_worker_backtest, pkg) for etq, pkg in paquetes_bt.items()}

            df_pesos = futuro_opt.result()
            for etq, fut in futuros_bt.items():
                serie_ret, resumen_hilo = fut.result()
                estrategias_res[etq] = serie_ret
                if resumen_hilo:
                    costos_res.update(resumen_hilo)

        return df_pesos, estrategias_res, costos_res

    @staticmethod
    def optimizar_modelos_cacheados(
            tickers_tuple: tuple, start_str: str, views_key: tuple, _y_m, rf_mensual: float, output_dir: str, _p_df,
            _q_df
    ):
        # Si ya está en sesión desde ejecutar_todo_en_paralelo, devolver sin recalcular
        cache_opt = st.session_state.get("ultimo_df_pesos_cache")
        clave_actual = (tickers_tuple, start_str, views_key)
        if cache_opt is not None and cache_opt[0] == clave_actual:
            return cache_opt[1]
        return _worker_optimizacion((_y_m, rf_mensual, output_dir, _p_df, _q_df))

    @staticmethod
    def ejecutar_backtesting_paralelo(
            tickers_tuple: tuple, start_str: str, costo_bps_val: int, freq_reb_val: int, views_key: tuple,
            _y_d, _y_m, rf_mensual: float, output_dir: str, _p_df, _q_df
    ):
        _, estrategias_res, costos_res = UIDataService.ejecutar_todo_en_paralelo(
            tickers_tuple, start_str, costo_bps_val, freq_reb_val, views_key,
            _y_d, _y_m, rf_mensual, output_dir, _p_df, _q_df
        )
        return estrategias_res, costos_res

    @staticmethod
    def construir_matrices_pq(tickers_sel: list[str], views_validas: list[dict]):
        views_activas = [
            v for v in views_validas
            if v["activo_1"] in tickers_sel and (v["tipo"] == "Absoluto" or v["activo_2"] in tickers_sel)
        ]
        filas_p, valores_q = [], []
        for v in views_activas:
            fila = {t: 0.0 for t in tickers_sel}
            fila[v["activo_1"]] = 1.0
            if v["tipo"] == "Relativo":
                fila[v["activo_2"]] = -1.0
            filas_p.append([fila[t] for t in tickers_sel])
            valores_q.append((v["retorno"] / 100.0) / 12.0)

        P = pd.DataFrame(filas_p, columns=tickers_sel) if filas_p else None
        Q = pd.DataFrame(valores_q) if valores_q else None
        views_key = tuple((v["tipo"], v["activo_1"], v["activo_2"], v["retorno"]) for v in views_activas)
        return views_activas, views_key, P, Q