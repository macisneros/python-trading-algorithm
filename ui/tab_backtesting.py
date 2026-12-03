import os
import pandas as pd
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
    rep.generar_reporte_completo()
    ruta_excel = os.path.join(output_dir, "resultados_backtesting.xlsx")
    if os.path.exists(ruta_excel):
        return pd.read_excel(ruta_excel, sheet_name="Metricas_Performance", index_col=0)
    return None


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

        if estrategias:
            df_curvas = pd.DataFrame(estrategias).dropna()
            if not df_curvas.empty:
                curvas_acum = (1.0 + df_curvas).cumprod()
                st.line_chart(curvas_acum, width='stretch')

        df_metricas = _generar_reporte_performance_cacheado(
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
        if df_metricas is not None:
            st.dataframe(df_metricas, width='stretch')

        if resumen_costos_bt:
            st.markdown("**Desglose de Rotación (Turnover) y Costos de Transacción Aplicados**")
            st.dataframe(pd.DataFrame(resumen_costos_bt).T, width='stretch')

        return {
            "estrategias": estrategias,
            "resumen_costos_bt": resumen_costos_bt,
            "df_metricas": df_metricas,
        }