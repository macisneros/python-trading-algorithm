import os
import glob
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from ui.data_service import UIDataService


class TabOptimizacionView:
    """Renderiza la pestaña 2: Optimización Estática y Portfolio Improvement Rule."""

    def __init__(
        self,
        tickers_validos: list[str],
        candidatos_sel: list[str],
        start_date,
        start_str: str,
        views_key: tuple,
        opt_key: tuple,
        y_mensual,
        rf_mensual: float,
        output_dir: str,
        p_df=None,
        q_df=None,
    ):
        self.tickers_validos = tickers_validos
        self.candidatos_sel = candidatos_sel
        self.start_date = start_date
        self.start_str = start_str
        self.views_key = views_key
        self.opt_key = opt_key
        self.y_mensual = y_mensual
        self.rf_mensual = rf_mensual
        self.output_dir = output_dir
        self.p_df = p_df
        self.q_df = q_df

    @staticmethod
    def _mostrar_pngs_individuales_colapsados(palabras_clave: list[str], icono: str = "📈"):
        archivos = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*.png"), recursive=True))
        seleccionados = [f for f in archivos if any(k.lower() in os.path.basename(f).lower() for k in palabras_clave)]
        for ruta in seleccionados:
            nombre_limpio = os.path.basename(ruta).replace(".png", "").replace("_", " ").title()
            with st.expander(f"{icono} {nombre_limpio}", expanded=True):
                st.image(ruta, width="stretch")

    def render(self) -> dict:
        st.subheader("Comparación de Asignación de Pesos por Modelo")
        df_pesos = UIDataService.optimizar_modelos_cacheados(
            tuple(self.tickers_validos),
            self.start_str,
            self.views_key,
            self.opt_key,
            self.y_mensual,
            self.rf_mensual,
            self.output_dir,
            self.p_df,
            self.q_df,
        )

        st.dataframe(
            df_pesos.style.format("{:.2%}"),
            width='stretch',
        )

        st.bar_chart(df_pesos, width='stretch')

        col_a, col_b = st.columns(2)
        with col_a:
            modelo_dona = st.selectbox("Selecciona modelo para visualizar distribución:", df_pesos.columns)
            serie_mod = df_pesos[modelo_dona]
            serie_sel = serie_mod[serie_mod > 0.005]
            if not serie_sel.empty:
                fig_pie = px.pie(
                    values=serie_sel.values, names=serie_sel.index, hole=0.45,
                    title=f"Pesos de Capital (%) - {modelo_dona}"
                )
                st.plotly_chart(fig_pie, width="stretch")
                if (serie_mod < -0.001).any():
                    st.caption("ℹ️ Las posiciones cortas (< 0%) se muestran en la tabla y barras laterales.")
            else:
                st.info(f"No hay posiciones largas > 0.5% para graficar en dona ({modelo_dona}).")

        with col_b:
            cov_anual = self.y_mensual[df_pesos.index].cov() * 12
            w_vec = df_pesos[modelo_dona].values
            vol_port = float(np.sqrt(max(float(w_vec.T @ cov_anual.values @ w_vec), 0.0)))
            if vol_port > 0:
                mrc = (cov_anual.values @ w_vec) / vol_port
                rc_pct = (w_vec * mrc) / vol_port * 100
            else:
                rc_pct = np.zeros_like(w_vec, dtype=float)

            df_rc = pd.DataFrame({
                "Activo": df_pesos.index,
                "Peso Capital (%)": w_vec * 100,
                "Contribución al Riesgo (%)": rc_pct
            })
            fig_rc = px.bar(
                df_rc, x="Activo", y=["Peso Capital (%)", "Contribución al Riesgo (%)"],
                barmode="group", title=f"Capital vs. Riesgo Aportado - {modelo_dona}"
            )
            fig_rc.update_layout(template="plotly_white")
            st.plotly_chart(fig_rc, width="stretch")

        artefactos_opt = UIDataService.generar_artefactos_optimizacion_cacheados(
            tuple(self.tickers_validos),
            self.start_str,
            self.views_key,
            self.opt_key,
            self.y_mensual,
            df_pesos,
            self.rf_mensual,
            self.output_dir,
        )

        fig_black_out = self._render_frontera_black(artefactos_opt.get("df_black"))

        png_bytes_opt = {
            "frontera_eficiente": artefactos_opt.get("frontera_eficiente_bytes"),
            "frontera_short": artefactos_opt.get("frontera_short_bytes"),
        }
        if png_bytes_opt["frontera_eficiente"]:
            with st.expander("📈 Frontera Eficiente y Comparación de Modelos", expanded=True):
                st.image(png_bytes_opt["frontera_eficiente"], width="stretch")
        if png_bytes_opt["frontera_short"]:
            with st.expander("📈 Impacto de Restricción de Ventas en Corto (Benninga Cap. 8)", expanded=True):
                st.image(png_bytes_opt["frontera_short"], width="stretch")

        if not png_bytes_opt["frontera_eficiente"] and not png_bytes_opt["frontera_short"]:
            self._mostrar_pngs_individuales_colapsados(
                ["frontera", "frontier", "pesos", "weights", "risk_contrib", "optimizacion"], icono="📈"
            )

        fig_pir_out, modelo_pir_out = self._render_pir(df_pesos)
        return {
            "df_pesos": df_pesos,
            "fig_black": fig_black_out,
            "fig_pir": fig_pir_out,
            "modelo_pir": modelo_pir_out,
            "png_bytes_opt": png_bytes_opt,
        }

    def _render_frontera_black(self, df_black: pd.DataFrame | None = None):
        ruta_black = os.path.join(self.output_dir, "frontera_teorema_black.xlsx")
        with st.expander("📈 Frontera Eficiente Interactiva (Teorema de Black — Combinación Convexa)", expanded=True):
            if df_black is None or df_black.empty:
                if not os.path.exists(ruta_black):
                    st.info("No se encontró `frontera_teorema_black.xlsx` en la carpeta de salida.")
                    return None
                df_black = pd.read_excel(ruta_black)

            try:
                if df_black.empty:
                    st.info("No hay puntos disponibles para la Frontera de Black.")
                    return None

                idx_max_sharpe = df_black["Sharpe_Ratio"].idxmax()
                fila_opt = df_black.loc[idx_max_sharpe]

                cols_meta = {"Alpha_Peso_X", "Peso_Y", "Retorno_Anual (%)", "Volatilidad_Anual (%)", "Sharpe_Ratio"}
                cols_activos = [c for c in df_black.columns if c not in cols_meta]

                col_f1, col_f2 = st.columns([1.15, 1])

                with col_f1:
                    fig_fb = px.scatter(
                        df_black,
                        x="Volatilidad_Anual (%)",
                        y="Retorno_Anual (%)",
                        color="Sharpe_Ratio",
                        color_continuous_scale="Viridis",
                        hover_data={
                            "Alpha_Peso_X": ":.2f",
                            "Peso_Y": ":.2f",
                            "Sharpe_Ratio": ":.3f",
                            "Volatilidad_Anual (%)": ":.2f",
                            "Retorno_Anual (%)": ":.2f",
                        },
                        title="Frontera Eficiente de Black (Color = Sharpe Ratio)",
                    )
                    fig_fb.update_traces(mode="lines+markers", marker=dict(size=8), line=dict(width=2))

                    fig_fb.add_trace(
                        go.Scatter(
                            x=[fila_opt["Volatilidad_Anual (%)"]],
                            y=[fila_opt["Retorno_Anual (%)"]],
                            mode="markers+text",
                            name=f"Max Sharpe ({fila_opt['Sharpe_Ratio']:.3f})",
                            text=[f"Max Sharpe ({fila_opt['Sharpe_Ratio']:.3f})"],
                            textposition="top left",
                            marker=dict(color="#d62728", size=14, symbol="star"),
                        )
                    )
                    fig_fb.update_layout(
                        template="plotly_white",
                        height=430,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    )
                    st.plotly_chart(fig_fb, width="stretch")

                with col_f2:
                    fig_area = go.Figure()
                    hay_cortos = any(df_black[act].min() < -0.05 for act in cols_activos)
                    for act in cols_activos:
                        if df_black[act].abs().max() > 0.1:
                            trace_kwargs = dict(
                                x=df_black["Volatilidad_Anual (%)"],
                                y=df_black[act],
                                mode="lines",
                                name=act,
                            )
                            if not hay_cortos:
                                trace_kwargs["stackgroup"] = "one"
                            fig_area.add_trace(go.Scatter(**trace_kwargs))

                    layout_area = dict(
                        title="Transición de Pesos (%) a lo largo de la Frontera",
                        xaxis_title="Volatilidad Anual (%)",
                        yaxis_title="Asignación de Capital (%)",
                        template="plotly_white",
                        height=430,
                        hovermode="x unified",
                    )
                    if not hay_cortos:
                        layout_area["yaxis"] = dict(range=[0, 100])
                    fig_area.update_layout(**layout_area)
                    st.plotly_chart(fig_area, width="stretch")

                return fig_fb
            except Exception as e:
                st.error(f"❌ Error al renderizar la Frontera de Black: {e}")
                return None

    def _render_pir(self, df_pesos: pd.DataFrame):
        fig_pir_out, modelo_pir_out = None, None
        with st.expander("🔍 Portfolio Improvement Rule: Exceso sobre Retorno Requerido (Δ Sharpe)", expanded=True):
            if not self.candidatos_sel:
                st.info("Escribe al menos un ticker en **Candidatos externos** en la barra lateral para evaluar su impacto.")
                return None, None

            modelo_pir_out = st.selectbox("Cartera base a evaluar:", df_pesos.columns, key="pir_modelo_base")
            try:
                y_m_cand = UIDataService.sincronizar_retornos_candidatos(self.candidatos_sel, self.start_date)
                cands_validos = [c for c in self.candidatos_sel if c in y_m_cand.columns]
                if not cands_validos:
                    st.warning("⚠️ No se encontraron datos válidos para los candidatos externos ingresados.")
                    return None, None

                w_base = df_pesos[modelo_pir_out].reindex(self.y_mensual.columns).fillna(0.0).values
                ret_port_s = pd.Series(
                    self.y_mensual.values @ w_base,
                    index=self.y_mensual.index,
                    name="Portafolio_Base"
                )
                rf_anual = config.RF_ANUAL
                vol_base_total = float(ret_port_s.std(ddof=1) * np.sqrt(12.0)) if len(ret_port_s) > 1 else 0.0
                mu_base_total = float(ret_port_s.mean() * 12.0)
                sharpe_base = (mu_base_total - rf_anual) / vol_base_total if vol_base_total > 0 else 0.0

                resultados_pir = []
                for cand in cands_validos:
                    par = pd.concat([y_m_cand[cand].rename("cand"), ret_port_s], axis=1).dropna()
                    if len(par) < 2:
                        continue

                    r_cand_m = par["cand"].values
                    r_port_m = par["Portafolio_Base"].values
                    var_port_m = float(np.var(r_port_m, ddof=1))
                    if var_port_m <= 1e-15:
                        continue

                    mu_port_anual = float(np.mean(r_port_m) * 12.0)
                    mu_cand_anual = float(np.mean(r_cand_m) * 12.0)
                    std_cand_m = float(np.std(r_cand_m, ddof=1))
                    vol_cand_anual = std_cand_m * np.sqrt(12.0)
                    sharpe_cand = (mu_cand_anual - rf_anual) / vol_cand_anual if vol_cand_anual > 0 else 0.0

                    cov_cand_port = float(np.cov(r_cand_m, r_port_m, ddof=1)[0, 1])
                    corr_cand_port = (
                        float(np.corrcoef(r_cand_m, r_port_m)[0, 1])
                        if std_cand_m > 0
                        else 0.0
                    )
                    beta_cand_port = cov_cand_port / var_port_m
                    retorno_requerido = rf_anual + beta_cand_port * (mu_port_anual - rf_anual)
                    exceso_pct = (mu_cand_anual - retorno_requerido) * 100.0

                    resultados_pir.append({
                        "Candidato": cand,
                        "Retorno Anual (%)": round(mu_cand_anual * 100.0, 2),
                        "Volatilidad Anual (%)": round(vol_cand_anual * 100.0, 2),
                        "Sharpe Individual": round(sharpe_cand, 2),
                        "Correlación vs. Base": round(corr_cand_port, 2),
                        "Beta vs. Base": round(beta_cand_port, 2),
                        "Retorno Requerido CAPM (%)": round(retorno_requerido * 100.0, 2),
                        "Exceso (%)": round(exceso_pct, 2),
                        "Veredicto (Δ Sharpe > 0)": "✅ Mejora Sharpe" if exceso_pct > 0 else "❌ Reduce Sharpe",
                    })

                if not resultados_pir:
                    st.warning("⚠️ No hubo suficientes meses comunes para evaluar los candidatos externos.")
                    return None, modelo_pir_out

                df_pir = pd.DataFrame(resultados_pir).sort_values(by="Exceso (%)", ascending=True)
                colores = ["#d9534f" if x < 0 else "#4cae4c" for x in df_pir["Exceso (%)"]]
                etiquetas = [f"{x:+.2f}%" for x in df_pir["Exceso (%)"]]

                fig_pir_out = go.Figure(go.Bar(
                    x=df_pir["Exceso (%)"],
                    y=df_pir["Candidato"],
                    orientation="h",
                    marker=dict(color=colores, line=dict(color="black", width=1)),
                    text=etiquetas,
                    textposition="outside",
                    textfont=dict(size=13, color="black", family="Arial Black"),
                ))

                rango_max = max(abs(df_pir["Exceso (%)"]).max() * 1.25, 5.0)
                fig_pir_out.add_vline(x=0, line_width=1.5, line_color="black")
                fig_pir_out.update_layout(
                    title=dict(
                        text=f"Portfolio Improvement Rule: Exceso sobre Retorno Requerido (Δ Sharpe) — Base: {modelo_pir_out}",
                        x=0.5,
                        xanchor="center",
                    ),
                    xaxis_title="Exceso sobre Umbral CAPM vs. Cartera Base (%)",
                    yaxis_title="Candidatos Externos",
                    xaxis=dict(range=[-rango_max, rango_max], showgrid=True, gridcolor="rgba(200,200,200,0.4)"),
                    template="plotly_white",
                    height=max(320, len(df_pir) * 65 + 120),
                )
                st.plotly_chart(fig_pir_out, width="stretch")

                df_pir_tabla = df_pir.sort_values(by="Exceso (%)", ascending=False).rename(
                    columns={"Exceso (%)": "Exceso sobre Umbral (%)"}
                )
                st.markdown(
                    f"**Detalle de Evaluación (`portfolio_improvement_rule`) — Cartera Base: `{modelo_pir_out}` (Sharpe Base: `{sharpe_base:.2f}`)**"
                )
                st.dataframe(df_pir_tabla, hide_index=True, width="stretch")
            except Exception as e:
                st.error(f"❌ Error al evaluar candidatos externos: {e}")

        return fig_pir_out, modelo_pir_out