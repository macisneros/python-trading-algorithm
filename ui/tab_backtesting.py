import os
import glob
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from performance_reporter import PerformanceReporter
from ui.data_service import UIDataService


@st.cache_data(ttl=3600, show_spinner="Calculando métricas de performance y SML...")
def _generar_reporte_performance_cacheado(
    tickers_tuple: tuple, start_str: str, costo_bps_val: int, freq_reb_val: int, views_key: tuple,
    _estrategias: dict, _spy_diario: pd.Series, rf_anual: float, output_dir: str
):
    rep = PerformanceReporter(
        estrategias=_estrategias, benchmark=_spy_diario,
        rf_anual=rf_anual, output_dir=output_dir
    )
    rep.generar_reporte_completo()
    ruta_excel = os.path.join(output_dir, 'resultados_backtesting.xlsx')
    if os.path.exists(ruta_excel):
        return pd.read_excel(ruta_excel, sheet_name='Metricas_Performance', index_col=0)
    return None


class TabBacktestingView:
    """Renderiza la Pestaña 3: Simulación Histórica Out-of-Sample y Métricas."""

    def __init__(self, tickers_sel: list[str], start_date, y_diario: pd.DataFrame, y_mensual: pd.DataFrame,
                 spy_diario: pd.Series, costo_bps: int, freq_reb: int, views_key: tuple, P, Q):
        self.tickers_sel = tickers_sel
        self.start_date = start_date
        self.y_diario = y_diario
        self.y_mensual = y_mensual
        self.spy_diario = spy_diario
        self.costo_bps = costo_bps
        self.freq_reb = freq_reb
        self.views_key = views_key
        self.P = P
        self.Q = Q

    def render(self) -> dict:
        st.subheader("Simulación Histórica Out-of-Sample (Neto de Costos)")
        estrategias, resumen_costos_bt = UIDataService.ejecutar_backtesting_paralelo(
            tuple(self.tickers_sel), str(self.start_date), self.costo_bps, self.freq_reb, self.views_key,
            self.y_diario, self.y_mensual, config.RF_MENSUAL, config.OUTPUT_DIR, self.P, self.Q
        )

        ret_rp = estrategias["Risk Parity"]
        spy_alineado = self.spy_diario.loc[ret_rp.index]
        todas_series = {**estrategias, 'SPY (Benchmark)': spy_alineado}

        fig_bt = go.Figure()
        for nombre, serie in todas_series.items():
            acum = ((1 + serie).cumprod() - 1) * 100
            estilo = dict(dash='dash', color='black') if 'SPY' in nombre else dict()
            fig_bt.add_trace(go.Scatter(x=acum.index, y=acum, mode='lines', name=nombre, line=estilo))
        fig_bt.update_layout(
            title="Retorno Acumulado Out-of-Sample (%)",
            xaxis_title="Fecha", yaxis_title="Retorno Acumulado (%)",
            template="plotly_white", height=450
        )
        st.plotly_chart(fig_bt, width="stretch")

        fig_dd = go.Figure()
        for nombre, serie in todas_series.items():
            riqueza = (1 + serie).cumprod()
            pico = riqueza.cummax()
            dd = ((riqueza - pico) / pico) * 100
            estilo = dict(dash='dash', color='black') if 'SPY' in nombre else dict()
            fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, mode='lines', name=nombre, line=estilo))
        fig_dd.update_layout(
            title="Curva de Drawdown Histórico (% desde Máximo)",
            xaxis_title="Fecha", yaxis_title="Drawdown (%)",
            template="plotly_white", height=380
        )
        st.plotly_chart(fig_dd, width="stretch")

        df_metricas = _generar_reporte_performance_cacheado(
            tuple(self.tickers_sel), str(self.start_date), self.costo_bps, self.freq_reb, self.views_key,
            estrategias, self.spy_diario, config.RF_ANUAL, config.OUTPUT_DIR
        )
        if df_metricas is not None:
            st.dataframe(df_metricas, width="stretch")

        if resumen_costos_bt:
            st.markdown("**Desglose de Rotación (Turnover) y Costos de Transacción Aplicados**")
            st.dataframe(pd.DataFrame(resumen_costos_bt).T, width="stretch")

        archivos_sml = glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*security_market_line*.png"), recursive=True)
        if archivos_sml:
            with st.expander("📈 Evaluación de Eficiencia Ex-Post: Security Market Line (SML)", expanded=True):
                st.image(archivos_sml[0], width="stretch")

        return {
            "fig_bt": fig_bt,
            "fig_dd": fig_dd,
            "df_metricas": df_metricas,
            "resumen_costos_bt": resumen_costos_bt,
        }