import os
import sys
import pandas as pd
from PIL import Image, ImageChops
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from tactical_trade_advisor import TacticalTradeAdvisor
from ui.data_service import UIDataService


def _recortar_margen_blanco(ruta_png: str, padding: int = 24):
    """Elimina el exceso de lienzo blanco cuando bbox_inches='tight' se desborda en Matplotlib."""
    if not os.path.exists(ruta_png):
        return
    try:
        with Image.open(ruta_png) as img:
            rgb = img.convert("RGB")
            fondo = Image.new("RGB", rgb.size, (255, 255, 255))
            diff = ImageChops.difference(rgb, fondo)
            bbox = diff.getbbox()
            if bbox:
                x0 = max(0, bbox[0] - padding)
                y0 = max(0, bbox[1] - padding)
                x1 = min(rgb.width, bbox[2] + padding)
                y1 = min(rgb.height, bbox[3] + padding)
                area_util = (x1 - x0) * (y1 - y0)
                area_total = rgb.width * rgb.height
                if area_util < area_total * 0.80:
                    recortada = img.crop((x0, y0, x1, y1))
                    recortada.save(ruta_png)
    except Exception:
        pass


@st.cache_data(ttl=3600, show_spinner="Calculando señales técnicas y generando tablero táctico...")
def _generar_tablero_tactico_cacheado(
    tickers_tuple: tuple,
    modelo_tactico: str,
    capital_total: float,
    riesgo_pct: float,
    views_key: tuple,
    start_str: str,
    opt_key: tuple,
    pesos_key: tuple,
    _ohlc: pd.DataFrame,
    _pesos_serie: pd.Series,
    output_dir: str,
):
    if _ohlc is None or _ohlc.empty or not isinstance(_ohlc.columns, pd.MultiIndex):
        return pd.DataFrame(), pd.DataFrame(), None, None

    lvl0 = _ohlc.columns.get_level_values(0)
    if "Close" not in lvl0 or "High" not in lvl0 or "Low" not in lvl0:
        return pd.DataFrame(), pd.DataFrame(), None, None

    tickers_list = [t for t in tickers_tuple if t in _ohlc["Close"].columns]
    if not tickers_list or config.BENCHMARK not in _ohlc["Close"].columns:
        return pd.DataFrame(), pd.DataFrame(), None, None

    advisor = TacticalTradeAdvisor(
        capital_total=capital_total,
        riesgo_por_trade=riesgo_pct,
    )

    vol_df = _ohlc["Volume"][tickers_list] if "Volume" in lvl0 else None
    pesos_al = _pesos_serie.reindex(tickers_list).fillna(0.0)

    cuadro_indicadores, cuadro_estrategias = advisor.generar_cuadros_decision(
        precios_close=_ohlc["Close"][tickers_list],
        precios_high=_ohlc["High"][tickers_list],
        precios_low=_ohlc["Low"][tickers_list],
        precios_volume=vol_df,
        spy_close=_ohlc["Close"][config.BENCHMARK],
        pesos_framework=pesos_al,
    )

    nombre_visual = modelo_tactico.replace("_", " ")
    ruta_tablero = advisor.graficar_tablero_decision(
        cuadro_indicadores=cuadro_indicadores,
        cuadro_estrategias=cuadro_estrategias,
        pesos_modelo=pesos_al,
        nombre_modelo=nombre_visual,
        output_dir=output_dir,
    )

    tablero_bytes = None
    if ruta_tablero and os.path.exists(ruta_tablero):
        _recortar_margen_blanco(ruta_tablero)
        with open(ruta_tablero, "rb") as f_tab:
            tablero_bytes = f_tab.read()

    return cuadro_indicadores, cuadro_estrategias, ruta_tablero, tablero_bytes


class TabTacticoView:
    """Renderiza la Pestaña 4: Mesa Táctica y Tablero de Ejecución."""

    def __init__(
        self,
        tickers_sel: list[str],
        df_pesos: pd.DataFrame,
        capital_total: float,
        riesgo_pct: float,
        views_key: tuple,
        start_str: str = "",
        opt_key: tuple = (),
    ):
        self.tickers_sel = tickers_sel
        self.df_pesos = df_pesos
        self.capital_total = capital_total
        self.riesgo_pct = riesgo_pct
        self.views_key = views_key
        self.start_str = start_str
        self.opt_key = opt_key

    @staticmethod
    def _firma_pesos(pesos_serie: pd.Series) -> tuple:
        return tuple((str(k), round(float(v), 6)) for k, v in pesos_serie.items())

    def render(self) -> dict:
        st.subheader("🎯 Mesa Táctica: Indicadores Técnicos, Consenso de Estrategias y Gestión de Riesgo")
        modelo_tactico = st.selectbox(
            "Selecciona el modelo de optimización base para asignar capital y lotaje:",
            options=list(self.df_pesos.columns),
            index=0,
        )

        df_ohlc = UIDataService.cargar_ohlc_tactico(tuple(self.tickers_sel), config.BENCHMARK)

        cuadro_indicadores, cuadro_estrategias, ruta_tablero, tablero_bytes = _generar_tablero_tactico_cacheado(
            tuple(self.tickers_sel),
            modelo_tactico,
            float(self.capital_total),
            float(self.riesgo_pct),
            self.views_key,
            self.start_str,
            self.opt_key,
            self._firma_pesos(self.df_pesos[modelo_tactico]),
            df_ohlc,
            self.df_pesos[modelo_tactico],
            config.OUTPUT_DIR,
        )

        tableros_todos = {}
        if st.session_state.get("generar_pdf_ahora", False):
            for mod in self.df_pesos.columns:
                if mod == modelo_tactico:
                    tableros_todos[mod] = {
                        "cuadro_indicadores": cuadro_indicadores,
                        "cuadro_estrategias": cuadro_estrategias,
                        "ruta_tablero": ruta_tablero,
                        "imagen_bytes": tablero_bytes,
                    }
                else:
                    c_ind_m, c_est_m, r_tab_m, b_tab_m = _generar_tablero_tactico_cacheado(
                        tuple(self.tickers_sel),
                        mod,
                        float(self.capital_total),
                        float(self.riesgo_pct),
                        self.views_key,
                        self.start_str,
                        self.opt_key,
                        self._firma_pesos(self.df_pesos[mod]),
                        df_ohlc,
                        self.df_pesos[mod],
                        config.OUTPUT_DIR,
                    )
                    tableros_todos[mod] = {
                        "cuadro_indicadores": c_ind_m,
                        "cuadro_estrategias": c_est_m,
                        "ruta_tablero": r_tab_m,
                        "imagen_bytes": b_tab_m,
                    }

        if cuadro_indicadores.empty:
            st.warning("⚠️ No se pudieron calcular señales técnicas con los datos OHLC descargados.")
        else:
            st.markdown("#### 1. Cuadro de Indicadores Técnicos por Activo")
            st.dataframe(cuadro_indicadores, width="stretch")

            st.markdown("#### 2. Cuadro de Estrategias, Consenso y Sizing Operativo")
            st.dataframe(cuadro_estrategias, width="stretch")

            st.markdown("#### 3. Tablero Visual de Ejecución")
            if tablero_bytes:
                st.image(tablero_bytes, width="stretch")
            elif ruta_tablero and os.path.exists(ruta_tablero):
                st.image(ruta_tablero, width="stretch")

        return {
            "modelo_tactico": modelo_tactico,
            "cuadro_indicadores": cuadro_indicadores,
            "cuadro_estrategias": cuadro_estrategias,
            "ruta_tablero": ruta_tablero,
            "tablero_bytes": tablero_bytes,
            "tableros_todos": tableros_todos,
        }