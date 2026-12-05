import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from performance_reporter import PerformanceReporter
from ui.data_service import UIDataService


@st.cache_data(ttl=3600, show_spinner="Calculando métricas de performance y SML...")
def _generar_reporte_performance_cacheado(
    tickers_tuple: tuple,
    start_str: str,
    costo_bps_val: int,
    freq_reb_val: int,
    views_key: tuple,
    opt_key: tuple,
    _estrategias: dict,
    _spy_diario: pd.Series,
    rf_anual: float,
    output_dir: str,
):
    rep = PerformanceReporter(
        estrategias=_estrategias,
        benchmark=_spy_diario,
        rf_anual=rf_anual,
        output_dir=output_dir,
    )
    df_metricas = rep.generar_reporte_completo()
    ruta_sml = os.path.join(output_dir, "security_market_line.png")
    sml_bytes = None
    if os.path.exists(ruta_sml):
        with open(ruta_sml, "rb") as f_sml:
            sml_bytes = f_sml.read()
    return df_metricas, sml_bytes


class TabBacktestingView:
    """Renderiza la pestaña 3: Backtesting Out-of-Sample."""

    def __init__(
        self,
        tickers_validos: list[str],
        start_str: str,
        costo_bps: int,
        freq_reb: int,
        views_key: tuple,
        opt_key: tuple,
        y_diario: pd.DataFrame,
        y_mensual: pd.DataFrame,
        spy_diario: pd.Series,
        rf_anual: float,
        rf_mensual: float,
        output_dir: str,
        p_df=None,
        q_df=None,
    ):
        self.tickers_validos = tickers_validos
        self.start_str = start_str
        self.costo_bps = costo_bps
        self.freq_reb = freq_reb
        self.views_key = views_key
        self.opt_key = opt_key
        self.y_diario = y_diario
        self.y_mensual = y_mensual
        self.spy_diario = spy_diario
        self.rf_anual = rf_anual
        self.rf_mensual = rf_mensual
        self.output_dir = output_dir
        self.p_df = p_df
        self.q_df = q_df

    def render(self):
        st.header("Simulación Histórica Out-of-Sample (Neto de Costos)")

        estrategias, resumen_costos_bt = UIDataService.ejecutar_backtesting_paralelo(
            tuple(self.tickers_validos),
            self.start_str,
            self.costo_bps,
            self.freq_reb,
            self.views_key,
            self.y_diario,
            self.y_mensual,
            self.rf_mensual,
            self.output_dir,
            opt_key=self.opt_key,
            _p_df=self.p_df,
            _q_df=self.q_df,
        )

        fig_bt = None
        fig_dd = None

        if estrategias:
            df_curvas = pd.DataFrame(estrategias).join(
                self.spy_diario.rename("SPY (Benchmark)"), how="inner"
            ).dropna()

            if not df_curvas.empty:
                fig_bt = go.Figure()
                for nombre in df_curvas.columns:
                    acum = ((1.0 + df_curvas[nombre]).cumprod() - 1.0) * 100.0
                    estilo = dict(dash="dash", color="black") if "SPY" in nombre else dict()
                    fig_bt.add_trace(
                        go.Scatter(x=acum.index, y=acum, mode="lines", name=nombre, line=estilo)
                    )
                fig_bt.update_layout(
                    title="Retorno Acumulado Out-of-Sample (%)",
                    xaxis_title="Fecha",
                    yaxis_title="Retorno Acumulado (%)",
                    template="plotly_white",
                    height=450,
                )
                st.plotly_chart(fig_bt, width="stretch")

                fig_dd = go.Figure()
                for nombre in df_curvas.columns:
                    riqueza = (1.0 + df_curvas[nombre]).cumprod()
                    pico = riqueza.cummax()
                    dd = ((riqueza - pico) / pico) * 100.0
                    estilo = dict(dash="dash", color="black") if "SPY" in nombre else dict()
                    fig_dd.add_trace(
                        go.Scatter(x=dd.index, y=dd, mode="lines", name=nombre, line=estilo)
                    )
                fig_dd.update_layout(
                    title="Curva de Drawdown Histórico (% desde Máximo)",
                    xaxis_title="Fecha",
                    yaxis_title="Drawdown (%)",
                    template="plotly_white",
                    height=380,
                )
                st.plotly_chart(fig_dd, width="stretch")

        df_metricas, sml_bytes = _generar_reporte_performance_cacheado(
            tuple(self.tickers_validos),
            self.start_str,
            self.costo_bps,
            self.freq_reb,
            self.views_key,
            self.opt_key,
            estrategias,
            self.spy_diario,
            self.rf_anual,
            self.output_dir,
        )
        if df_metricas is not None and not df_metricas.empty:
            st.dataframe(df_metricas, width="stretch")

        if resumen_costos_bt:
            st.markdown("**Desglose de Rotación (Turnover) y Costos de Transacción Aplicados**")
            st.dataframe(pd.DataFrame(resumen_costos_bt).T, width="stretch")

        if sml_bytes:
            with st.expander("📈 Evaluación de Eficiencia Ex-Post: Security Market Line (SML)", expanded=True):
                st.image(sml_bytes, width="stretch")

        return {
            "estrategias": estrategias,
            "resumen_costos_bt": resumen_costos_bt,
            "df_metricas": df_metricas,
            "fig_bt": fig_bt,
            "fig_dd": fig_dd,
            "sml_png_bytes": sml_bytes,
        }