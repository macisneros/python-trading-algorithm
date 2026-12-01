import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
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
    _ohlc: pd.DataFrame,
    _pesos_serie: pd.Series,
    output_dir: str,
):
    tickers_list = list(tickers_tuple)
    advisor = TacticalTradeAdvisor(
        capital_total=capital_total,
        riesgo_por_trade=riesgo_pct,
    )

    cuadro_indicadores, cuadro_estrategias = advisor.generar_cuadros_decision(
        precios_close=_ohlc["Close"][tickers_list],
        precios_high=_ohlc["High"][tickers_list],
        precios_low=_ohlc["Low"][tickers_list],
        precios_volume=_ohlc["Volume"][tickers_list],
        spy_close=_ohlc["Close"][config.BENCHMARK],
        pesos_framework=_pesos_serie,
    )

    plt.close("all")
    nombre_visual = modelo_tactico.replace("_", " ")

    advisor.graficar_tablero_decision(
        cuadro_indicadores=cuadro_indicadores,
        cuadro_estrategias=cuadro_estrategias,
        pesos_modelo=_pesos_serie,
        nombre_modelo=nombre_visual,
        output_dir=output_dir,
    )
    plt.close("all")

    nombre_png = f"tablero_decision_{nombre_visual.lower()}.png"
    ruta_tablero = os.path.join(output_dir, "tableros_decision", nombre_png)
    if not os.path.exists(ruta_tablero):
        ruta_tablero = os.path.join(output_dir, nombre_png)

    _recortar_margen_blanco(ruta_tablero)

    return cuadro_indicadores, cuadro_estrategias, ruta_tablero


class TabTacticoView:
    """Renderiza la Pestaña 4: Mesa Táctica y Tablero de Ejecución."""

    def __init__(
        self,
        tickers_sel: list[str],
        df_pesos: pd.DataFrame,
        capital_total: float,
        riesgo_pct: float,
        views_key: tuple,
    ):
        self.tickers_sel = tickers_sel
        self.df_pesos = df_pesos
        self.capital_total = capital_total
        self.riesgo_pct = riesgo_pct
        self.views_key = views_key

    def render(self) -> dict:
        st.subheader("🎯 Mesa Táctica: Indicadores Técnicos, Consenso de Estrategias y Gestión de Riesgo")
        modelo_tactico = st.selectbox(
            "Selecciona el modelo de optimización base para asignar capital y lotaje:",
            options=list(self.df_pesos.columns),
            index=0,
        )

        df_ohlc = UIDataService.cargar_ohlc_tactico(tuple(self.tickers_sel), config.BENCHMARK)

        cuadro_indicadores, cuadro_estrategias, ruta_tablero = _generar_tablero_tactico_cacheado(
            tuple(self.tickers_sel),
            modelo_tactico,
            float(self.capital_total),
            float(self.riesgo_pct),
            self.views_key,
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
                    }
                else:
                    c_ind_m, c_est_m, r_tab_m = _generar_tablero_tactico_cacheado(
                        tuple(self.tickers_sel),
                        mod,
                        float(self.capital_total),
                        float(self.riesgo_pct),
                        self.views_key,
                        df_ohlc,
                        self.df_pesos[mod],
                        config.OUTPUT_DIR,
                    )
                    tableros_todos[mod] = {
                        "cuadro_indicadores": c_ind_m,
                        "cuadro_estrategias": c_est_m,
                        "ruta_tablero": r_tab_m,
                    }

        st.markdown("#### 1. Cuadro de Indicadores Técnicos por Activo")
        st.dataframe(cuadro_indicadores, width="stretch")

        st.markdown("#### 2. Cuadro de Estrategias, Consenso y Sizing Operativo")
        st.dataframe(cuadro_estrategias, width="stretch")

        st.markdown("#### 3. Tablero Visual de Ejecución")
        if os.path.exists(ruta_tablero):
            st.image(ruta_tablero, width="stretch")

        return {
            "modelo_tactico": modelo_tactico,
            "cuadro_indicadores": cuadro_indicadores,
            "cuadro_estrategias": cuadro_estrategias,
            "ruta_tablero": ruta_tablero,
            "tableros_todos": tableros_todos,
        }