import os
import glob
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

import config
from ui.data_service import UIDataService


class TabRiesgoView:
    """Renderiza la Pestaña 1: Diagnóstico Estadístico, Riesgo-Retorno, Covarianza, Volatilidad, Betas, Solvencia, Incertidumbre, Correlaciones y Distribuciones."""

    def __init__(self, tickers_sel: list[str], start_date, y_diario: pd.DataFrame,
                 y_mensual: pd.DataFrame, spy_diario: pd.Series = None):
        self.tickers_sel = tickers_sel
        self.start_date = start_date
        self.y_diario = y_diario
        self.y_mensual = y_mensual
        self.spy_diario = spy_diario

    def _construir_figura_riesgo_retorno(self):
        df_rr = pd.DataFrame({
            "Ticker": self.y_diario.columns,
            "Retorno Anual (%)": (self.y_diario.mean() * 252 * 100).values,
            "Volatilidad Anual (%)": (self.y_diario.std() * np.sqrt(252) * 100).values,
        })
        fig_rr = px.scatter(
            df_rr,
            x="Volatilidad Anual (%)",
            y="Retorno Anual (%)",
            text="Ticker",
            color="Ticker",
            symbol="Ticker",
            color_discrete_sequence=px.colors.qualitative.Plotly,
            title="Mapa de Rentabilidad vs. Riesgo Anualizado",
        )
        fig_rr.update_traces(textposition="top center", marker=dict(size=12))
        fig_rr.update_layout(template="plotly_white", showlegend=True, height=460)
        return fig_rr

    def _construir_figura_volatilidades(self, ventana: int = 22):
        vol_movil = self.y_diario.rolling(ventana).std() * np.sqrt(252) * 100
        fig = go.Figure()
        for col in vol_movil.columns:
            fig.add_trace(
                go.Scatter(
                    x=vol_movil.index,
                    y=vol_movil[col],
                    mode="lines",
                    name=col,
                    line=dict(width=1.6),
                )
            )
        fig.update_layout(
            title=f"Evolución Comparativa de Volatilidad Móvil Anualizada (Ventana {ventana}d)",
            xaxis_title="Fecha",
            yaxis_title="Volatilidad Anualizada (%)",
            template="plotly_white",
            hovermode="x unified",
            height=450,
        )
        return fig

    def _construir_figura_correlacion(self):
        corr = self.y_mensual.corr().round(2)
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        corr_triangular = corr.where(~mask)

        fig = px.imshow(
            corr_triangular,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="equal",
            title="Matriz de Correlación Mensual (Pearson)",
        )
        fig.update_traces(
            hovertemplate="Activo X: %{x}<br>Activo Y: %{y}<br>Correlación: %{z:.2f}<extra></extra>"
        )
        fig.update_layout(
            template="plotly_white",
            height=520,
            margin=dict(l=40, r=20, t=55, b=40),
            xaxis_title="",
            yaxis_title="",
            coloraxis_colorbar=dict(title="Corr"),
        )
        return fig

    @staticmethod
    def _crear_figura_campana(
            serie: pd.Series,
            titulo: str,
            eje_x: str,
            color_barras: str,
            decimales: int = 2,
            nbins: int = 20,
            recortar_outliers_eje: bool = False,
    ) -> go.Figure:
        if serie is None or serie.empty:
            fig = go.Figure()
            fig.update_layout(title=titulo, template="plotly_white", height=430)
            return fig

        media = float(serie.mean())
        std = float(serie.std()) if len(serie) > 1 else 0.0
        mediana = float(serie.median())
        var_95 = float(np.percentile(serie, 5))

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=serie,
                nbinsx=nbins,
                histnorm="probability density",
                name="Frecuencia Empírica",
                marker=dict(color=color_barras, line=dict(color="black", width=1)),
                opacity=0.78,
            )
        )

        if std > 0:
            x_min = media - 4.0 * std if recortar_outliers_eje else min(serie.min(), media - 3.5 * std)
            x_max = media + 4.0 * std if recortar_outliers_eje else max(serie.max(), media + 3.5 * std)
            x_grid = np.linspace(x_min, x_max, 250)
            y_norm = stats.norm.pdf(x_grid, loc=media, scale=std)
            fig.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=y_norm,
                    mode="lines",
                    name="Campana Gaussiana Teórica",
                    line=dict(color="#9467bd", width=2.4),
                )
            )

        fig.add_vline(
            x=media,
            line_dash="solid",
            line_color="#1f77b4",
            line_width=2,
            annotation_text=f"Media: {media:.{decimales}f}%",
            annotation_position="top right",
        )
        fig.add_vline(
            x=mediana,
            line_dash="dash",
            line_color="orange",
            line_width=2,
            annotation_text=f"Mediana (Q2): {mediana:.{decimales}f}%",
            annotation_position="top left",
        )
        fig.add_vline(
            x=var_95,
            line_dash="dot",
            line_color="#d62728",
            line_width=2.2,
            annotation_text=f"VaR 95% (P5): {var_95:.{decimales}f}%",
            annotation_position="bottom left",
        )

        layout_kwargs = dict(
            title=titulo,
            xaxis_title=eje_x,
            yaxis_title="Densidad de Probabilidad",
            template="plotly_white",
            height=430,
            bargap=0.05,
            margin=dict(l=30, r=20, t=70, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        if recortar_outliers_eje and std > 0:
            layout_kwargs["xaxis"] = dict(range=[media - 4.0 * std, media + 4.0 * std])

        fig.update_layout(**layout_kwargs)
        return fig

    def _construir_histogramas_y_estadisticas_activo(self, activo: str):
        serie_m = self.y_mensual[activo].dropna() * 100
        serie_d = self.y_diario[activo].dropna() * 100

        fig_mensual = self._crear_figura_campana(
            serie=serie_m,
            titulo=f"Retornos Mensuales vs. Campana Gaussiana — {activo}",
            eje_x="Retorno Mensual (%)",
            color_barras="rgba(44, 160, 44, 0.70)",
            decimales=2,
            nbins=32,
            recortar_outliers_eje=False,
        )
        fig_diaria = self._crear_figura_campana(
            serie=serie_d,
            titulo=f"Retornos Diarios vs. Campana Gaussiana — {activo}",
            eje_x="Retorno Diario (%)",
            color_barras="rgba(31, 119, 180, 0.70)",
            decimales=3,
            nbins=110,
            recortar_outliers_eje=True,
        )

        def _stats_col(s: pd.Series, factor_anual: float, dec_media: int) -> list[str]:
            if s is None or s.empty:
                return ["0"] + ["N/A"] * 13
            m = float(s.mean())
            sd = float(s.std()) if len(s) > 1 else 0.0
            sk = float(s.skew()) if len(s) > 2 else np.nan
            kt = float(s.kurt()) if len(s) > 3 else np.nan
            return [
                f"{len(s)}",
                f"{m:.{dec_media}f}%",
                f"{sd:.{dec_media}f}%",
                f"{m * factor_anual:.2f}%",
                f"{sd * np.sqrt(factor_anual):.2f}%",
                f"{float(s.min()):.2f}%",
                f"{float(np.percentile(s, 5)):.2f}%",
                f"{float(np.percentile(s, 25)):.2f}%",
                f"{float(s.median()):.2f}%",
                f"{float(np.percentile(s, 75)):.2f}%",
                f"{float(np.percentile(s, 95)):.2f}%",
                f"{float(s.max()):.2f}%",
                f"{sk:.3f}" if pd.notna(sk) else "N/A",
                f"{kt:.3f}" if pd.notna(kt) else "N/A",
            ]

        tabla_detalle = pd.DataFrame({
            "Métrica Estadística": [
                "Observaciones (T)",
                "Media (%)",
                "Desviación Estándar (%)",
                "Retorno Anualizado (%)",
                "Volatilidad Anualizada (%)",
                "Mínimo / Peor Caída (%)",
                "Percentil 5% - VaR 95% (%)",
                "Cuartil 1 - Q1 25% (%)",
                "Mediana - Q2 50% (%)",
                "Cuartil 3 - Q3 75% (%)",
                "Percentil 95% (%)",
                "Máximo / Mejor Subida (%)",
                "Asimetría (Skewness)",
                "Curtosis en Exceso",
            ],
            "Retornos Mensuales": _stats_col(serie_m, 12.0, 2),
            "Retornos Diarios": _stats_col(serie_d, 252.0, 3),
        })

        return fig_mensual, fig_diaria, tabla_detalle

    def render(self) -> dict:
        res_diag = UIDataService.generar_diagnosticos_cacheados(
            tuple(self.tickers_sel),
            str(self.start_date),
            self.y_diario,
            self.y_mensual,
            self.spy_diario,
            config.RF_ANUAL,
            config.OUTPUT_DIR,
        )
        df_cov_diag = res_diag[0] if isinstance(res_diag, tuple) else res_diag
        firma_img = f"{'_'.join(self.tickers_sel)}_{self.start_date}"

        # 1. Mapa de Rentabilidad vs. Riesgo Anualizado
        fig_rr = self._construir_figura_riesgo_retorno()
        with st.expander("📍 Mapa de Rentabilidad vs. Riesgo Anualizado", expanded=True):
            st.plotly_chart(fig_rr, width="stretch", key=f"rr_{firma_img}")

        png_bytes_riesgo = res_diag.get("png_bytes", {}) if isinstance(res_diag, dict) else {}

        # 2. Matriz de Covarianza y Estabilidad Numérica (Benninga)
        st.subheader("Matriz de Covarianza y Estabilidad Numérica (Benninga)")
        df_benninga = res_diag.get("diagnostico_benninga")
        df_cov = res_diag.get("diagnostico_covarianza")

        if df_benninga is not None and not df_benninga.empty:
            st.markdown("**Diagnóstico de Covarianza (Benninga)**")
            st.dataframe(df_benninga, width='stretch', hide_index=True)

        if df_cov is not None and not df_cov.empty:
            st.markdown("**Diagnóstico de Covarianza y Estabilidad**")
            df_cov_show = df_cov.reset_index() if df_cov.index.name else df_cov
            st.dataframe(df_cov_show, width='stretch', hide_index=True)

        # 3. Evolución Comparativa de Volatilidad Móvil Anualizada
        fig_vol_global = self._construir_figura_volatilidades(ventana=22)
        with st.expander("🌊 Evolución Comparativa de Volatilidad Móvil Anualizada (Ventana 22d)", expanded=True):
            st.plotly_chart(fig_vol_global, width="stretch", key=f"vol_{firma_img}")

        # 4. Clustermap Jerárquico (Ward) y Matriz de Correlación
        ruta_cluster = os.path.join(config.OUTPUT_DIR, "clusters_activos.png")
        bytes_cluster = png_bytes_riesgo.get("clusters")
        fig_corr = self._construir_figura_correlacion()
        with st.expander("🖼️ Clustermap Jerárquico (Ward) y Matriz de Correlación", expanded=True):
            col_clust, col_corr = st.columns(2)
            with col_clust:
                if bytes_cluster:
                    st.image(bytes_cluster, width="stretch")
                elif os.path.exists(ruta_cluster):
                    st.image(ruta_cluster, width="stretch")
                else:
                    st.info("No se encontró `clusters_activos.png` en la carpeta de salida.")
            with col_corr:
                st.plotly_chart(fig_corr, width="stretch", key=f"corr_{firma_img}")

        # 5. Distribución de Retornos (Campana Gaussiana) y Data Estadística por Activo
        with st.expander("📊 Distribución de Retornos (Campana Gaussiana) y Data Estadística por Activo", expanded=True):
            col_sel_act, col_sel_freq = st.columns([0.6, 0.4])
            with col_sel_act:
                activo_dist = st.selectbox(
                    "Selecciona un activo para inspeccionar su distribución y estadísticas:",
                    options=self.tickers_sel,
                    key="sel_activo_gauss",
                )
            with col_sel_freq:
                frecuencia_dist = st.selectbox(
                    "Frecuencia de retornos:",
                    options=["Mensual", "Diario"],
                    key="sel_freq_gauss",
                )

            fig_mensual, fig_diaria, tabla_detalle = self._construir_histogramas_y_estadisticas_activo(activo_dist)
            es_mensual = frecuencia_dist == "Mensual"
            fig_seleccionada = fig_mensual if es_mensual else fig_diaria
            col_tabla = "Retornos Mensuales" if es_mensual else "Retornos Diarios"

            st.plotly_chart(fig_seleccionada, width="stretch", key=f"hist_{activo_dist}_{frecuencia_dist}_{firma_img}")
            st.markdown(f"**Resumen Estadístico ({col_tabla}) — {activo_dist}**")
            st.dataframe(
                tabla_detalle[["Métrica Estadística", col_tabla]],
                width="stretch",
                hide_index=True,
            )

        # 6. Diagnóstico de Riesgo Sistemático (Beta vs. R²)
        ruta_betas = os.path.join(config.OUTPUT_DIR, "diagnostico_beta_r2.png")
        bytes_betas = png_bytes_riesgo.get("beta_r2")
        archivos_betas = [ruta_betas] if os.path.exists(ruta_betas) else sorted([
            f for f in glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*beta*.png"), recursive=True)
        ])
        with st.expander(f"📐 Diagnóstico de Riesgo Sistemático (Beta vs. R² contra {config.BENCHMARK})", expanded=True):
            if bytes_betas:
                st.image(bytes_betas, width="stretch")
            elif archivos_betas:
                for ruta_b in archivos_betas:
                    st.image(ruta_b, width="stretch")
            else:
                st.info("No se encontró el gráfico de Betas y R² en la carpeta de salida.")

        # 7. Incertidumbre de Estimación y No-Normalidad
        ruta_inc = os.path.join(config.OUTPUT_DIR, "incertidumbre_y_no_normalidad.png")
        bytes_inc = png_bytes_riesgo.get("incertidumbre")
        archivos_inc = [ruta_inc] if os.path.exists(ruta_inc) else sorted([
            f for f in glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*incertidumbre*.png"), recursive=True)
        ])
        with st.expander("🎯 Incertidumbre de Estimación (Error Estándar) y No-Normalidad", expanded=True):
            if bytes_inc:
                st.image(bytes_inc, width="stretch")
            elif archivos_inc:
                for ruta_i in archivos_inc:
                    st.image(ruta_i, width="stretch")
            else:
                st.info("No se encontró el gráfico de incertidumbre de estimación en la carpeta de salida.")

        # 8. Diagnóstico Fundamental de Solvencia (Altman Z-Score)
        ruta_zscore = os.path.join(config.OUTPUT_DIR, "altman_zscore_solvencia.png")
        bytes_altman = png_bytes_riesgo.get("altman")
        archivos_zscore = [ruta_zscore] if os.path.exists(ruta_zscore) else []
        with st.expander("🏦 Diagnóstico Fundamental de Solvencia (Altman Z-Score)", expanded=True):
            if bytes_altman:
                st.image(bytes_altman, width="stretch")
            elif archivos_zscore:
                for ruta_z in archivos_zscore:
                    st.image(ruta_z, width="stretch")
            else:
                st.info(
                    "No se generó gráfico de Altman Z-Score (aplica solo a acciones corporativas con estados financieros)."
                )

        archivos_cluster = [
            p for p in [ruta_cluster, os.path.join(config.OUTPUT_DIR, "correlaciones.png")]
            if os.path.exists(p)
        ]

        return {
            "df_cov_diag": df_cov_diag,
            "fig_rr": fig_rr,
            "fig_vol": fig_vol_global,
            "fig_riesgo_retorno": fig_rr,
            "fig_volatilidades": fig_vol_global,
            "fig_correlacion": fig_corr,
            "png_bytes_riesgo": png_bytes_riesgo,
            "archivos_cluster": archivos_cluster,
            "archivos_betas": archivos_betas,
            "archivos_zscore": archivos_zscore,
            "archivos_inc": archivos_inc,
        }