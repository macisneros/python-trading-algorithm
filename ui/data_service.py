import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from backtest_engine import BacktestEngine
from portfolio_optimizer import PortfolioOptimizer
from risk_diagnostics import RiskDiagnostics


_DEFAULTS_OPT = {
    "ms_method_cov": "ledoit",
    "ms_permitir_cortos": False,
    "ms_ventana_meses": 0,
    "mr_method_cov": "ledoit",
    "mr_permitir_cortos": False,
    "mr_ventana_meses": 0,
    "rp_method_cov": "ledoit",
    "rp_ventana_meses": 0,
    "bl_method_cov": "ledoit",
    "bl_emrp_pct": 5.5,
    "bl_ventana_meses": 0,
}


def _leer_bytes_si_existe(ruta: str) -> bytes | None:
    if ruta and os.path.exists(ruta):
        with open(ruta, "rb") as f:
            return f.read()
    return None


def _extraer_precios_cierre(data: pd.DataFrame, tickers_esperados: list[str]) -> pd.DataFrame:
    """Normaliza la salida de `yf.download` a un DataFrame de precios Close indexado por ticker."""
    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = data.columns.get_level_values(0)
        if "Close" in lvl0:
            precios = data["Close"]
        elif "Adj Close" in lvl0:
            precios = data["Adj Close"]
        else:
            lvl1 = data.columns.get_level_values(1)
            campo = "Close" if "Close" in lvl1 else "Adj Close"
            precios = data.xs(campo, axis=1, level=1)
    elif "Close" in data.columns:
        col_name = tickers_esperados[0] if len(tickers_esperados) == 1 else "Close"
        precios = data[["Close"]].rename(columns={"Close": col_name})
    elif "Adj Close" in data.columns:
        col_name = tickers_esperados[0] if len(tickers_esperados) == 1 else "Adj Close"
        precios = data[["Adj Close"]].rename(columns={"Adj Close": col_name})
    else:
        precios = data

    if isinstance(precios, pd.Series):
        precios = precios.to_frame(name=tickers_esperados[0])
    return precios


def _normalizar_ventana(val: int) -> int | None:
    return None if not val or int(val) <= 0 else int(val)


def _worker_backtest(args):
    """Worker concurrente para cada estrategia de backtesting."""
    (
        etiqueta, nombre_modelo, y_d, y_m, rf_mensual, output_dir,
        costo_bps_val, freq_reb_val, p_df, q_df,
        method_cov, permitir_cortos, ventana_meses, emrp_mensual
    ) = args
    opt_proc = PortfolioOptimizer(
        y_mensual=y_m, rf_mensual=rf_mensual, method_cov=method_cov, output_dir=output_dir
    )
    bt_proc = BacktestEngine(y_diario=y_d, y_mensual=y_m, optimizer=opt_proc, costo_bps=costo_bps_val)
    if nombre_modelo == "Equal Weight":
        serie = bt_proc.calcular_equal_weight(freq_meses=freq_reb_val, ventana_meses=ventana_meses)
    elif nombre_modelo == "BL":
        serie = bt_proc.ejecutar_backtest(
            modelo="BL", freq_meses=freq_reb_val, ventana_meses=ventana_meses,
            P=p_df, Q=q_df, method_cov=method_cov, emrp_mensual=emrp_mensual
        )
    else:
        serie = bt_proc.ejecutar_backtest(
            modelo=nombre_modelo, freq_meses=freq_reb_val, ventana_meses=ventana_meses,
            method_cov=method_cov, permitir_cortos=permitir_cortos
        )
    resumen = {}
    if bt_proc.resumen_costos:
        resumen[etiqueta] = next(iter(bt_proc.resumen_costos.values()))
    return serie, resumen


def _worker_optimizacion(args):
    """Worker concurrente para la optimización estática con parámetros independientes por modelo."""
    y_m, rf_mensual, output_dir, p_df, q_df, opt_cfg_raw = args
    opt_cfg = {**_DEFAULTS_OPT, **(opt_cfg_raw or {})}

    opt_ms = PortfolioOptimizer(
        y_mensual=y_m, rf_mensual=rf_mensual,
        method_cov=opt_cfg["ms_method_cov"], output_dir=output_dir
    )
    w_sharpe = opt_ms.optimizar_sharpe(permitir_cortos=opt_cfg["ms_permitir_cortos"])

    opt_mr = PortfolioOptimizer(
        y_mensual=y_m, rf_mensual=rf_mensual,
        method_cov=opt_cfg["mr_method_cov"], output_dir=output_dir
    )
    w_min = opt_mr.optimizar_min_risk(permitir_cortos=opt_cfg["mr_permitir_cortos"])

    opt_rp = PortfolioOptimizer(
        y_mensual=y_m, rf_mensual=rf_mensual,
        method_cov=opt_cfg["rp_method_cov"], output_dir=output_dir
    )
    w_rp = opt_rp.optimizar_risk_parity(method_cov=opt_cfg["rp_method_cov"])

    emrp_bl_mensual = (float(opt_cfg["bl_emrp_pct"]) / 100.0) / 12.0
    opt_bl = PortfolioOptimizer(
        y_mensual=y_m, rf_mensual=rf_mensual, emrp_mensual=emrp_bl_mensual,
        method_cov=opt_cfg["bl_method_cov"], output_dir=output_dir
    )
    w_bl = opt_bl.optimizar_black_litterman(
        P=p_df, Q=q_df, method_cov=opt_cfg["bl_method_cov"], emrp_mensual=emrp_bl_mensual
    )

    return pd.DataFrame({
        "Max_Sharpe": w_sharpe,
        "Min_Risk": w_min,
        "Risk_Parity": w_rp,
        "Black_Litterman": w_bl,
    })


class UIDataService:
    """Servicio de datos, matrices Black-Litterman, optimización y backtesting cacheado."""

    @staticmethod
    def construir_matrices_pq(tickers_validos: list[str], views_validas: list[dict]):
        n = len(tickers_validos)
        if not views_validas or n == 0:
            return [], (), None, None

        p_rows = []
        q_vals = []
        views_limpias = []
        for v in views_validas:
            fila = np.zeros(n, dtype=float)
            a1 = v.get("activo_1")
            a2 = v.get("activo_2")
            ret_anual = float(v.get("retorno", 0.0))
            ret_mensual = (ret_anual / 100.0) / 12.0

            if a1 not in tickers_validos:
                continue
            idx1 = tickers_validos.index(a1)

            if v.get("tipo") == "Relativo":
                if a2 not in tickers_validos or a2 == a1:
                    continue
                idx2 = tickers_validos.index(a2)
                fila[idx1] = 1.0
                fila[idx2] = -1.0
                views_limpias.append({"tipo": "Relativo", "activo_1": a1, "activo_2": a2, "retorno": ret_anual})
            else:
                fila[idx1] = 1.0
                views_limpias.append({"tipo": "Absoluto", "activo_1": a1, "activo_2": "-", "retorno": ret_anual})

            p_rows.append(fila)
            q_vals.append([ret_mensual])

        if not p_rows:
            return [], (), None, None

        p_df = pd.DataFrame(p_rows, columns=tickers_validos)
        q_df = pd.DataFrame(q_vals, columns=["Retorno_Esperado"])
        views_key = tuple(
            (v["tipo"], v["activo_1"], v["activo_2"], float(v["retorno"]))
            for v in views_limpias
        )
        return views_limpias, views_key, p_df, q_df

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner="Sincronizando precios históricos...")
    def sincronizar_datos_mercado(tickers_list: list[str], benchmark_ticker: str, start_date):
        start_str = str(start_date)
        todos = list(dict.fromkeys(list(tickers_list) + [benchmark_ticker]))
        data = yf.download(
            todos,
            start=start_str,
            auto_adjust=True,
            progress=False,
            threads=False
        )
        if data is None or data.empty:
            raise ValueError("No se recibieron datos históricos desde yfinance.")

        precios = _extraer_precios_cierre(data, todos)
        # Eliminar columnas completamente vacías (tickers inválidos) antes de alinear
        precios = precios.dropna(axis=1, how="all").dropna(how="all")
        if benchmark_ticker not in precios.columns:
            raise ValueError(f"No se encontraron datos para el benchmark {benchmark_ticker}.")

        # Alinear todos los activos al calendario bursátil real del benchmark (evita distorsión
        # por fines de semana con cripto como BTC-USD y garantiza filas sin NaN para Ledoit-Wolf)
        spy_precios = precios[benchmark_ticker].dropna()
        precios_dias_bench = precios.loc[spy_precios.index]

        activos_cols = list(dict.fromkeys(t for t in tickers_list if t in precios_dias_bench.columns))
        if not activos_cols:
            raise ValueError("Ninguno de los tickers seleccionados devolvió datos históricos válidos.")

        precios_activos = precios_dias_bench[activos_cols].ffill().dropna()
        if precios_activos.empty:
            raise ValueError("No existen fechas comunes con precios válidos para los tickers seleccionados.")

        spy_alineado = spy_precios.reindex(precios_activos.index).dropna()
        idx_comun = precios_activos.index.intersection(spy_alineado.index)
        precios_activos = precios_activos.loc[idx_comun]
        spy_alineado = spy_alineado.loc[idx_comun]

        spy_diario = spy_alineado.pct_change().dropna()
        y_diario = precios_activos.pct_change().dropna()

        precios_mensual = precios_activos.resample("ME").last().dropna()
        y_mensual = precios_mensual.pct_change().dropna()

        return y_diario, spy_diario, y_mensual

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner="Sincronizando candidatos externos...")
    def sincronizar_retornos_candidatos(candidatos_list: list[str], start_date):
        cands = list(dict.fromkeys(candidatos_list))
        if not cands:
            return pd.DataFrame()
        data = yf.download(
            cands,
            start=str(start_date),
            auto_adjust=True,
            progress=False,
            threads=False
        )
        if data is None or data.empty:
            return pd.DataFrame()

        precios = _extraer_precios_cierre(data, cands).dropna(axis=1, how="all")
        if precios.empty:
            return pd.DataFrame()

        precios_m = precios.ffill().resample("ME").last().dropna(how="all")
        return precios_m.pct_change().dropna(how="all")

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner="Calculando diagnósticos de riesgo y actualizando gráficos...")
    def generar_diagnosticos_cacheados(
            tickers_tuple: tuple,
            start_str: str,
            _y_d,
            _y_m,
            _spy_d,
            rf_anual: float = 0.04,
            output_dir: str = "outputs",
            ventana_meses: int | None = None,
    ):
        """Calcula y cachea diagnósticos, matriz de covarianza y regenera los PNG diagnósticos."""
        cov_m = _y_m.cov()
        cov_a = cov_m * 12.0
        corr_m = _y_m.corr()
        vol_anual = _y_m.std() * np.sqrt(12.0)
        ret_anual = _y_m.mean() * 12.0

        diag = RiskDiagnostics(y_diario=_y_d, y_mensual=_y_m, output_dir=output_dir)
        res_completos = diag.ejecutar_diagnostico_completo(
            benchmark_diario=_spy_d,
            ventana_vol=22,
            ventana_cov_meses=ventana_meses,
            modo_rapido_ui=True,
        )

        df_benninga = UIDataService._construir_tabla_diagnostico(_y_m, ventana_meses=ventana_meses)
        df_covarianza = res_completos.get(
            "covarianza",
            UIDataService._construir_tabla_diagnostico(_y_m, ventana_meses=ventana_meses),
        )

        png_bytes = {
            "clusters": _leer_bytes_si_existe(os.path.join(output_dir, "clusters_activos.png")),
            "beta_r2": _leer_bytes_si_existe(os.path.join(output_dir, "diagnostico_beta_r2.png")),
            "incertidumbre": _leer_bytes_si_existe(os.path.join(output_dir, "incertidumbre_y_no_normalidad.png")),
            "altman": _leer_bytes_si_existe(os.path.join(output_dir, "altman_zscore_solvencia.png")),
        }

        return {
            "cov_mensual": cov_m,
            "cov_anual": cov_a,
            "matriz_cov": cov_a,
            "corr_mensual": corr_m,
            "vol_anual": vol_anual,
            "ret_anual": ret_anual,
            "rf_anual": rf_anual,
            "output_dir": output_dir,
            "diagnostico_benninga": df_benninga,
            "diagnostico_covarianza": df_covarianza,
            "regresion_mercado": res_completos.get("regresion_mercado"),
            "incertidumbre": res_completos.get("incertidumbre"),
            "altman_zscore": res_completos.get("altman_zscore"),
            "png_bytes": png_bytes,
        }

    @staticmethod
    def _construir_tabla_diagnostico(df_retornos: pd.DataFrame, ventana_meses: int | None = None) -> pd.DataFrame:
        n_activos = int(df_retornos.shape[1])
        t_hist = int(df_retornos.shape[0])

        def _estado(ratio: float, cond: float) -> str:
            if ratio < 2.0 or cond > 150.0 or not np.isfinite(cond):
                return "Crítica / Casi Singular (Usar Shrinkage/RP)"
            if ratio < 5.0 or cond > 100.0:
                return "Moderada"
            return "Estable"

        def _cond_num(sub_df: pd.DataFrame) -> float:
            if len(sub_df) < 2 or n_activos == 0:
                return float("inf")
            cov_m = sub_df.cov().values
            if not np.isfinite(cov_m).all():
                return float("inf")
            vals = np.linalg.eigvalsh(cov_m)
            # Si algún eigenvalor es <= 1e-12, la matriz es singular o casi singular (condición = inf)
            if len(vals) < n_activos or vals.min() <= 1e-12:
                return float("inf")
            return round(float(vals.max() / vals.min()), 2)

        ratio_hist = round(t_hist / n_activos, 2) if n_activos > 0 else 0.0
        cond_hist = _cond_num(df_retornos)

        if ventana_meses and int(ventana_meses) > 0:
            t_win = min(int(ventana_meses), t_hist)
        else:
            t_win = min(t_hist, max(12, 2 * n_activos))

        sub_win = df_retornos.tail(t_win) if t_win > 0 else df_retornos
        ratio_win = round(len(sub_win) / n_activos, 2) if n_activos > 0 else 0.0
        cond_win = _cond_num(sub_win)

        return pd.DataFrame([
            {
                "Muestra": f"Historial Completo (T={t_hist} meses, N={n_activos})",
                "Ratio_T_sobre_N": ratio_hist,
                "Numero_Condicion": cond_hist,
                "Estado_Numerico": _estado(ratio_hist, cond_hist),
            },
            {
                "Muestra": f"Ventana Backtest (T={len(sub_win)} meses, N={n_activos})",
                "Ratio_T_sobre_N": ratio_win,
                "Numero_Condicion": cond_win,
                "Estado_Numerico": _estado(ratio_win, cond_win),
            },
        ])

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
        if df is not None and not df.empty and not isinstance(df.columns, pd.MultiIndex) and len(tickers_list) == 1:
            df.columns = pd.MultiIndex.from_product([df.columns, tickers_list])
        return df

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner="Cargando datos OHLC tácticos...")
    def cargar_ohlc_tactico(tickers_tuple: tuple, benchmark_ticker: str = "SPY"):
        """Devuelve un DataFrame OHLC con niveles (Campo, Ticker) para la Mesa Táctica."""
        todos = tuple(dict.fromkeys(list(tickers_tuple) + ([benchmark_ticker] if benchmark_ticker else [])))
        if not todos:
            return pd.DataFrame()

        df_raw = UIDataService._descargar_lote_ohlc(todos)
        if df_raw is None or df_raw.empty:
            return pd.DataFrame()

        if isinstance(df_raw.columns, pd.MultiIndex):
            lvl0 = list(df_raw.columns.get_level_values(0).unique())
            lvl1 = list(df_raw.columns.get_level_values(1).unique())
            campos_ohlc = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}

            if not any(c in campos_ohlc for c in lvl0) and any(c in campos_ohlc for c in lvl1):
                df_ohlc = df_raw.swaplevel(0, 1, axis=1)
            else:
                df_ohlc = df_raw

            if "Close" not in df_ohlc.columns.get_level_values(0) and "Adj Close" in df_ohlc.columns.get_level_values(0):
                adj = df_ohlc["Adj Close"]
                for col in adj.columns:
                    df_ohlc[("Close", col)] = adj[col]

            return df_ohlc.sort_index(axis=1)

        return df_raw

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner="Ejecutando modelos y backtesting...")
    def ejecutar_todo_en_paralelo(
        tickers_tuple: tuple,
        start_str: str,
        costo_bps_val: int,
        freq_reb_val: int,
        views_key: tuple,
        opt_key: tuple,
        _y_d,
        _y_m,
        rf_mensual: float,
        output_dir: str,
        _p_df=None,
        _q_df=None,
    ):
        opt_cfg = {**_DEFAULTS_OPT, **(dict(opt_key) if opt_key else {})}

        emrp_bl_mensual = (float(opt_cfg["bl_emrp_pct"]) / 100.0) / 12.0
        ventanas_auto = [
            v for v in (
                _normalizar_ventana(opt_cfg["ms_ventana_meses"]),
                _normalizar_ventana(opt_cfg["mr_ventana_meses"]),
                _normalizar_ventana(opt_cfg["rp_ventana_meses"]),
                _normalizar_ventana(opt_cfg["bl_ventana_meses"]),
            ) if v is not None
        ]
        ventana_ew = min(ventanas_auto) if ventanas_auto else None

        config_bt = {
            "Max Sharpe": ("Sharpe", opt_cfg["ms_method_cov"], opt_cfg["ms_permitir_cortos"], _normalizar_ventana(opt_cfg["ms_ventana_meses"]), None),
            "Risk Parity": ("RP", opt_cfg["rp_method_cov"], False, _normalizar_ventana(opt_cfg["rp_ventana_meses"]), None),
            "Min Risk": ("MinRisk", opt_cfg["mr_method_cov"], opt_cfg["mr_permitir_cortos"], _normalizar_ventana(opt_cfg["mr_ventana_meses"]), None),
            "Equal Weight": ("Equal Weight", "ledoit", False, ventana_ew, None),
            "Black-Litterman": ("BL", opt_cfg["bl_method_cov"], False, _normalizar_ventana(opt_cfg["bl_ventana_meses"]), emrp_bl_mensual),
        }

        paquetes_bt = {
            etiqueta: (
                etiqueta, cod, _y_d, _y_m, rf_mensual, output_dir, costo_bps_val, freq_reb_val, _p_df, _q_df,
                m_cov, p_cortos, v_meses, emrp_m
            )
            for etiqueta, (cod, m_cov, p_cortos, v_meses, emrp_m) in config_bt.items()
            if etiqueta != "Black-Litterman" or (_p_df is not None and _q_df is not None)
        }

        estrategias_res, costos_res = {}, {}

        with ThreadPoolExecutor(max_workers=6) as exec_pool:
            futuro_opt = exec_pool.submit(_worker_optimizacion, (_y_m, rf_mensual, output_dir, _p_df, _q_df, opt_cfg))
            futuros_bt = {etq: exec_pool.submit(_worker_backtest, pkg) for etq, pkg in paquetes_bt.items()}

            df_pesos = futuro_opt.result()
            for etq, fut in futuros_bt.items():
                serie_ret, resumen_hilo = fut.result()
                estrategias_res[etq] = serie_ret
                if resumen_hilo:
                    costos_res.update(resumen_hilo)

        return df_pesos, estrategias_res, costos_res

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner="Generando frontera eficiente y análisis de Benninga...")
    def generar_artefactos_optimizacion_cacheados(
        tickers_tuple: tuple,
        start_str: str,
        views_key: tuple,
        opt_key: tuple,
        _y_m: pd.DataFrame,
        _df_pesos: pd.DataFrame,
        rf_mensual: float,
        output_dir: str,
    ) -> dict:
        """Genera y cachea la Frontera de Black y los gráficos de frontera eficientes actualizados."""
        opt_cfg = {**_DEFAULTS_OPT, **(dict(opt_key) if opt_key else {})}
        opt = PortfolioOptimizer(
            y_mensual=_y_m,
            rf_mensual=rf_mensual,
            method_cov=opt_cfg["ms_method_cov"],
            output_dir=output_dir,
        )

        df_black = opt.reconstruir_frontera_black(
            w_x=_df_pesos["Max_Sharpe"],
            w_y=_df_pesos["Min_Risk"],
            n_puntos=25,
        )
        try:
            opt.graficar_frontera_modelos(_df_pesos)
        except Exception:
            pass
        try:
            opt.comparar_fronteras_restriccion(n_puntos=35)
        except Exception:
            pass
        try:
            opt.auditar_eficiencia_mv(_df_pesos)
        except Exception:
            pass

        return {
            "df_black": df_black,
            "frontera_eficiente_bytes": _leer_bytes_si_existe(os.path.join(output_dir, "frontera_eficiente.png")),
            "frontera_short_bytes": _leer_bytes_si_existe(os.path.join(output_dir, "comparacion_fronteras_short_sales.png")),
        }

    @staticmethod
    def optimizar_modelos_cacheados(
        tickers_tuple: tuple,
        start_str: str,
        views_key: tuple,
        opt_key: tuple,
        _y_m,
        rf_mensual: float,
        output_dir: str,
        _p_df=None,
        _q_df=None,
    ):
        cache_opt = st.session_state.get("ultimo_df_pesos_cache")
        clave_actual = (tickers_tuple, start_str, views_key, opt_key)
        if cache_opt is not None and cache_opt[0] == clave_actual:
            return cache_opt[1]
        return _worker_optimizacion((_y_m, rf_mensual, output_dir, _p_df, _q_df, dict(opt_key) if opt_key else {}))

    @staticmethod
    def ejecutar_backtesting_paralelo(
        tickers_tuple: tuple,
        start_str: str,
        costo_bps_val: int,
        freq_reb_val: int,
        views_key: tuple,
        _y_d,
        _y_m,
        rf_mensual: float,
        output_dir: str,
        opt_key: tuple = (),
        _p_df=None,
        _q_df=None,
    ):
        _, estrategias_res, costos_res = UIDataService.ejecutar_todo_en_paralelo(
            tickers_tuple,
            start_str,
            costo_bps_val,
            freq_reb_val,
            views_key,
            opt_key,
            _y_d,
            _y_m,
            rf_mensual,
            output_dir,
            _p_df,
            _q_df,
        )
        return estrategias_res, costos_res