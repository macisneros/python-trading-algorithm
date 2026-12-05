import os
import sys
import time
import warnings
import streamlit as st
import plotly.io as pio

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

warnings.filterwarnings("ignore", category=UserWarning, module="cvxpy")
pio.renderers.default = "json"

import config
from ui.state_manager import StateManager
from ui.sidebar_view import SidebarView
from ui.data_service import UIDataService
from ui.tab_riesgo import TabRiesgoView
from ui.tab_optimizacion import TabOptimizacionView
from ui.tab_backtesting import TabBacktestingView
from ui.tab_tactico import TabTacticoView
from ui.pdf_exporter import PDFReportExporter


class PortfolioApp:
    """Orquestador principal con descarga/borrado incremental y renderizado bajo demanda."""

    def __init__(self):
        st.set_page_config(
            page_title="Warren Health",
            page_icon="📈",
            layout="wide"
        )
        self.state_manager = StateManager()
        self.sidebar = SidebarView(self.state_manager)
        self.pdf_exporter = PDFReportExporter(self.state_manager)

    def run(self):
        self.state_manager.renderizar_overlay_activo()
        self.state_manager.inicializar_memoria()

        st.title("📈 Plataforma Cuantitativa de Optimización & Backtesting")

        params = self.sidebar.render_controles_principales()
        tickers_sel = params["tickers_sel"]

        t_inicio = time.perf_counter()
        try:
            y_diario, spy_diario, y_mensual = UIDataService.sincronizar_datos_mercado(
                tickers_sel, config.BENCHMARK, params["start_date"]
            )
        except Exception as e:
            st.error(f"❌ Error al sincronizar datos para ({tickers_sel}). Detalle: {e}")
            st.stop()

        tickers_validos = [t for t in tickers_sel if t in y_mensual.columns and t in y_diario.columns]
        if len(tickers_validos) < len(tickers_sel):
            faltantes = set(tickers_sel) - set(tickers_validos)
            st.warning(f"⚠️ Sin datos suficientes para: {', '.join(sorted(faltantes))}. Se omitirán.")
            st.session_state.lista_tickers = [t for t in st.session_state.lista_tickers if t not in faltantes]

        if len(tickers_validos) < 3:
            st.error("❌ Se requieren al menos 3 activos con datos históricos válidos para ejecutar el modelo.")
            st.stop()

        y_diario = y_diario[tickers_validos]
        y_mensual = y_mensual[tickers_validos]
        if len(y_mensual) < 2:
            st.error("❌ El rango de fechas seleccionado tiene menos de 2 meses completos. Selecciona una fecha anterior.")
            st.stop()

        params["tickers_sel"] = tickers_validos
        t_datos = time.perf_counter()

        views_activas, views_key, P, Q = UIDataService.construir_matrices_pq(
            tickers_validos, params["views_validas"]
        )

        self.sidebar.render_acciones_finales(params, views_activas)

        opt_key = tuple(sorted(params["opt_independientes"].items()))

        try:
            df_pesos, _, _ = UIDataService.ejecutar_todo_en_paralelo(
                tuple(tickers_validos), str(params["start_date"]), params["costo_bps"], params["freq_reb"],
                views_key, opt_key, y_diario, y_mensual, config.RF_MENSUAL, config.OUTPUT_DIR, P, Q
            )
        except Exception as e:
            st.error(f"❌ Error durante la optimización o el backtesting: {e}")
            st.stop()
        st.session_state["ultimo_df_pesos_cache"] = (
            (tuple(tickers_validos), str(params["start_date"]), views_key, opt_key),
            df_pesos
        )
        t_paralelo = time.perf_counter()

        secciones = [
            "1️⃣ Riesgo & Diagnóstico",
            "2️⃣ Optimización Estática",
            "3️⃣ Backtesting Out-of-Sample",
            "4️⃣ Mesa Táctica & Ejecución",
        ]
        vista_activa = st.segmented_control(
            "Sección activa:",
            options=secciones,
            default=secciones[0],
            label_visibility="collapsed"
        ) or secciones[0]

        st.markdown("---")

        generando_pdf = st.session_state.get("generar_pdf_ahora", False)
        res_t1, res_t2, res_t3, res_t4 = {}, {"df_pesos": df_pesos}, {}, {}

        if vista_activa == secciones[0] or generando_pdf:
            res_t1 = TabRiesgoView(tickers_validos, params["start_date"], y_diario, y_mensual, spy_diario).render()

        if vista_activa == secciones[1] or generando_pdf:
            res_t2 = TabOptimizacionView(
                tickers_validos=tickers_validos,
                candidatos_sel=params["candidatos_sel"],
                start_date=params["start_date"],
                start_str=str(params["start_date"]),
                views_key=views_key,
                opt_key=opt_key,
                y_mensual=y_mensual,
                rf_mensual=config.RF_MENSUAL,
                output_dir=config.OUTPUT_DIR,
                p_df=P,
                q_df=Q,
            ).render()

        if vista_activa == secciones[2] or generando_pdf:
            res_t3 = TabBacktestingView(
                tickers_validos=tickers_validos,
                start_str=str(params["start_date"]),
                costo_bps=params["costo_bps"],
                freq_reb=params["freq_reb"],
                views_key=views_key,
                opt_key=opt_key,
                y_diario=y_diario,
                y_mensual=y_mensual,
                spy_diario=spy_diario,
                rf_anual=config.RF_ANUAL,
                rf_mensual=config.RF_MENSUAL,
                output_dir=config.OUTPUT_DIR,
                p_df=P,
                q_df=Q,
            ).render()

        if vista_activa == secciones[3] or generando_pdf:
            res_t4 = TabTacticoView(
                tickers_sel=tickers_validos,
                df_pesos=res_t2["df_pesos"],
                capital_total=params["capital_total"],
                riesgo_pct=params["riesgo_pct"],
                views_key=views_key,
                start_str=str(params["start_date"]),
                opt_key=opt_key,
            ).render()

        t_fin = time.perf_counter()

        if generando_pdf:
            contexto_pdf = {
                "params": params,
                "views_activas_finales": views_activas,
                "y_mensual": y_mensual,
                **res_t1,
                **res_t2,
                **res_t3,
                **res_t4,
            }
            self.pdf_exporter.ejecutar_si_solicitado(contexto_pdf)


if __name__ == "__main__":
    app = PortfolioApp()
    app.run()