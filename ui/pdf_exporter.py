import copy
import glob
import io
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

import config
from pdf_reporter import construir_reporte_pdf
from ui.state_manager import StateManager


@st.cache_data(ttl=3600, show_spinner=False)
def _render_histograma_mpl(ticker_act: str, serie_retornos: pd.Series) -> bytes:
    ret_p = serie_retornos.dropna() * 100
    fig, ax = plt.subplots(figsize=(5.8, 3.4), dpi=130)
    if ret_p.empty:
        ax.text(0.5, 0.5, "Sin datos", ha="center", va="center", fontsize=10)
        ax.set_title(f"Histograma Mensual - {ticker_act}", fontsize=10, fontweight="bold")
    else:
        m_v, med_v, v95_v = float(ret_p.mean()), float(ret_p.median()), float(np.percentile(ret_p, 5))
        ax.hist(ret_p, bins=15, color="#66bb6a", edgecolor="black", linewidth=0.8)
        ax.axvline(m_v, color="#1f77b4", linewidth=1.8, label=f"Media: {m_v:.2f}%")
        ax.axvline(med_v, color="#ff9800", linestyle="--", linewidth=1.8, label=f"Mediana: {med_v:.2f}%")
        ax.axvline(v95_v, color="#d32f2f", linestyle=":", linewidth=1.8, label=f"VaR 95%: {v95_v:.2f}%")
        ax.set_title(f"Histograma Mensual - {ticker_act}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Retorno (%)", fontsize=8.5)
        ax.set_ylabel("Meses", fontsize=8.5)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(ttl=3600, show_spinner=False)
def _render_dona_mpl(mod_nombre: str, pesos_serie: pd.Series) -> bytes:
    s = pesos_serie[pesos_serie > 0.005]
    colores = list(plt.cm.tab10.colors) + list(plt.cm.Set3.colors)

    fig, ax = plt.subplots(figsize=(5.8, 3.6), dpi=130)
    if s.empty:
        s_abs = pesos_serie.abs()
        s = s_abs[s_abs > 0.005]
    if s.empty:
        ax.text(0.5, 0.5, "Sin posiciones > 0.5%", ha="center", va="center", fontsize=10)
        ax.axis("off")
    else:
        paleta_uso = [colores[i % len(colores)] for i in range(len(s))]
        _, _, autotexts = ax.pie(
            s.values,
            labels=s.index,
            autopct="%1.1f%%",
            pctdistance=0.78,
            startangle=90,
            colors=paleta_uso,
            wedgeprops=dict(width=0.45, edgecolor="white", linewidth=1.0),
            textprops=dict(fontsize=8),
        )
        for at in autotexts:
            at.set_fontsize(7.2)
            at.set_color("#111111")
        ax.axis("equal")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(ttl=3600, show_spinner=False)
def _render_correlacion_mpl(tickers_tuple: tuple[str, ...], start_str: str, _y_mensual: pd.DataFrame) -> bytes:
    corr = _y_mensual.corr()
    if corr.empty:
        return b""
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    corr_vis = corr.where(~mask)
    n = len(corr.columns)
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=130)
    im = ax.imshow(corr_vis.values, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(n):
        for j in range(n):
            val = corr_vis.values[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color="#111111")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Matriz de Correlacion Mensual (Pearson)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(ttl=3600, show_spinner=False)
def _render_barras_riesgo_mpl(
    mod_nombre: str, activos: tuple[str, ...], pesos_pct: tuple[float, ...], rc_pct: tuple[float, ...]
) -> bytes:
    x = np.arange(len(activos))
    ancho = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=130)
    ax.bar(x - ancho / 2, pesos_pct, ancho, label="Peso Capital (%)", color="#1f77b4")
    ax.bar(x + ancho / 2, rc_pct, ancho, label="Contribución al Riesgo (%)", color="#ff7f0e")
    ax.set_title(f"Capital vs. Riesgo Aportado - {mod_nombre}", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(activos, fontsize=8.5)
    ax.set_ylabel("Porcentaje (%)", fontsize=9)
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(ttl=3600, show_spinner=False)
def _render_plotly_como_mpl(_fig, cache_key: str, titulo_fallback: str = "") -> bytes:
    """Extrae los arrays reales de una figura Plotly (líneas, scatter y barras H/V) y los dibuja en Matplotlib."""
    if isinstance(_fig, str):
        _fig = pio.from_json(_fig)

    paleta = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
    marcadores = ["o", "s", "^", "D", "v", "P", "X", "*"]

    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=125)
    tiene_barras_h = False

    for idx, traza in enumerate(_fig.data):
        t_type = traza.type or "scatter"
        nombre = str(traza.name or f"Serie {idx + 1}")
        if traza.x is None or traza.y is None:
            continue

        x_arr = np.asarray(traza.x, dtype=object).ravel()
        y_arr = np.asarray(traza.y, dtype=object).ravel()
        if x_arr.size == 0 or y_arr.size == 0:
            continue

        color = "#111111" if "SPY" in nombre else paleta[idx % len(paleta)]

        # 1. Gráficas de Barras (horizontales y verticales, ej. Portfolio Improvement Rule)
        if t_type == "bar":
            orientacion = getattr(traza, "orientation", None) or ("h" if isinstance(y_arr[0], str) else "v")
            colores_raw = getattr(traza.marker, "color", None)

            if orientacion == "h":
                tiene_barras_h = True
                x_num = pd.to_numeric(pd.Series(x_arr), errors="coerce").to_numpy()
                y_labels = [str(v) for v in y_arr]
                if isinstance(colores_raw, (list, tuple, np.ndarray)) and len(colores_raw) == len(x_num):
                    bar_colors = list(colores_raw)
                elif isinstance(colores_raw, str):
                    bar_colors = colores_raw
                else:
                    bar_colors = ["#2ca02c" if v >= 0 else "#d62728" for v in x_num]

                y_pos = np.arange(len(y_labels))
                barras = ax.barh(y_pos, x_num, color=bar_colors, height=0.55, edgecolor="none", zorder=3)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(y_labels, fontsize=8.5)
                ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1, zorder=4)

                # Etiquetas de valor en cada barra
                span = max(np.nanmax(np.abs(x_num)) * 0.18, 0.2) if x_num.size > 0 else 0.5
                ax.set_xlim(min(0.0, np.nanmin(x_num)) - span, max(0.0, np.nanmax(x_num)) + span)
                for bar, val in zip(barras, x_num):
                    if not np.isnan(val):
                        offset = 4 if val >= 0 else -4
                        align_h = "left" if val >= 0 else "right"
                        ax.annotate(
                            f"{val:+.2f}%",
                            xy=(val, bar.get_y() + bar.get_height() / 2),
                            xytext=(offset, 0),
                            textcoords="offset points",
                            va="center",
                            ha=align_h,
                            fontsize=8,
                            fontweight="bold",
                            color="#222222",
                        )
            else:
                y_num = pd.to_numeric(pd.Series(y_arr), errors="coerce").to_numpy()
                x_labels = [str(v) for v in x_arr]
                x_pos = np.arange(len(x_labels))
                ax.bar(x_pos, y_num, color=color, width=0.55, label=nombre, zorder=3)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(x_labels, fontsize=8.5)
            continue

        # 2. Gráficas de Líneas y Dispersión (Scatter)
        y_num = pd.to_numeric(pd.Series(y_arr), errors="coerce").to_numpy()
        if np.all(np.isnan(y_num)):
            continue

        # Líneas de referencia horizontales (2 puntos con mismo valor Y)
        if y_num.size == 2 and x_arr.size != 2 and np.isclose(y_num[0], y_num[1], equal_nan=False):
            ax.axhline(float(y_num[0]), color=color, linestyle="--", linewidth=1.1, label=nombre)
            continue

        if x_arr.size != y_num.size:
            continue

        try:
            if isinstance(x_arr[0], str) and len(x_arr[0]) >= 10 and x_arr[0][4] == "-":
                x_plot = pd.to_datetime(x_arr)
            else:
                x_num = pd.to_numeric(pd.Series(x_arr), errors="coerce")
                x_plot = x_num.to_numpy() if not x_num.isna().all() else x_arr
        except Exception:
            x_plot = x_arr

        if t_type in ("scatter", "scattergl"):
            modo = str(traza.mode or "lines")
            if "lines" in modo:
                marker_kw = {"marker": "o", "markersize": 4} if "markers" in modo else {}
                ax.plot(x_plot, y_num, label=nombre, color=color, linewidth=1.6, **marker_kw)
            else:
                ax.scatter(
                    x_plot, y_num, label=nombre, color=color,
                    marker=marcadores[idx % len(marcadores)], s=55, zorder=3
                )
                textos = traza.text
                if isinstance(textos, (list, tuple, np.ndarray)):
                    for xv, yv, txt in zip(x_plot, y_num, textos):
                        if not np.isnan(yv):
                            ax.annotate(
                                str(txt), (xv, float(yv)),
                                textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5
                            )
                elif isinstance(textos, str) and x_arr.size == 1 and not np.isnan(y_num[0]):
                    ax.annotate(
                        textos, (x_plot[0], float(y_num[0])),
                        textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5
                    )

    titulo = (_fig.layout.title.text if _fig.layout.title and _fig.layout.title.text else titulo_fallback)
    xlabel = (_fig.layout.xaxis.title.text if _fig.layout.xaxis and _fig.layout.xaxis.title else "")
    ylabel = (_fig.layout.yaxis.title.text if _fig.layout.yaxis and _fig.layout.yaxis.title else "")

    ax.set_title(str(titulo), fontsize=10.5, fontweight="bold")
    if xlabel:
        ax.set_xlabel(str(xlabel), fontsize=8.5)
    if ylabel:
        ax.set_ylabel(str(ylabel), fontsize=8.5)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(True, axis="x" if tiene_barras_h else "both", alpha=0.25)
    if len(_fig.data) > 1 and not tiene_barras_h:
        ax.legend(fontsize=7.5, loc="best", ncol=2 if len(_fig.data) > 6 else 1)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125)
    plt.close(fig)
    return buf.getvalue()


class PDFReportExporter:
    """Construye el reporte PDF ejecutivo de forma secuencial con renderizado rápido y cacheado."""

    def __init__(self, state_manager: StateManager):
        self.sm = state_manager

    def ejecutar_si_solicitado(self, contexto: dict):
        if not st.session_state.get("generar_pdf_ahora", False):
            return

        try:
            params = contexto["params"]
            tickers_sel = params["tickers_sel"]
            candidatos_sel = params["candidatos_sel"]
            y_mensual = contexto["y_mensual"]
            df_pesos = contexto["df_pesos"]
            modelo_tactico = contexto.get("modelo_tactico", "N/A")
            tableros_todos = contexto.get("tableros_todos", {})
            views_activas = contexto.get("views_activas_finales", [])
            opt_ind = params.get("opt_independientes", {})

            parametros_ui = {
                "Universo de Activos": ", ".join(tickers_sel),
                "Candidatos Externos": ", ".join(candidatos_sel) if candidatos_sel else "Ninguno",
                "Fecha Inicio Historico": str(params["start_date"]),
                "Frecuencia Rebalanceo": f"{params['freq_reb']} meses",
                "Costos de Transaccion": f"{params['costo_bps']} bps",
                "Capital Total": f"${params['capital_total']:,.0f}",
                "Riesgo Maximo por Trade": f"{params['riesgo_pct'] * 100:.2f}% (${params['capital_total'] * params['riesgo_pct']:,.0f})",
                "Modelos Optimizados": ", ".join(df_pesos.columns),
                "Modelo Tactico Activo (Tab 4)": modelo_tactico,
            }

            df_stats_todos = self._calcular_tabla_estadisticas(tickers_sel, y_mensual)

            # A) Distribuciones mensuales frescas desde y_mensual actual (evita PNGs obsoletos en disco)
            distribuciones_todos = []
            for t in tickers_sel:
                img_bytes = _render_histograma_mpl(t, y_mensual[t])
                distribuciones_todos.append((f"Distribucion Mensual - {t}", img_bytes))

            # B) Donas por modelo (Matplotlib rápido + caché)
            donas_todos_modelos = []
            for mod_nombre in df_pesos.columns:
                img_bytes = _render_dona_mpl(mod_nombre, df_pesos[mod_nombre])
                donas_todos_modelos.append((f"Pesos de Capital (%) - {mod_nombre}", img_bytes))

            # C) Gráficas principales de la UI (Matplotlib rápido + caché completo por todos los parámetros)
            firma_views = str([(v.get("tipo"), v.get("activo_1"), v.get("activo_2"), v.get("retorno")) for v in views_activas])
            firma_opt = str(sorted(opt_ind.items()))
            firma_cands = ",".join(candidatos_sel)
            clave_cache = (
                f"{','.join(tickers_sel)}_{params['start_date']}_{params['freq_reb']}_{params['costo_bps']}"
                f"_{firma_views}_{firma_opt}_{firma_cands}"
            )
            figuras_bytes_ui = []

            for titulo_p, fig_p in [
                ("Mapa de Rentabilidad vs. Riesgo Anualizado", contexto.get("fig_rr")),
                ("Volatilidad Movil Anualizada (22 dias)", contexto.get("fig_vol")),
            ]:
                if fig_p is not None:
                    img_mpl = _render_plotly_como_mpl(fig_p, f"{clave_cache}_{titulo_p}", titulo_p)
                    figuras_bytes_ui.append((titulo_p, img_mpl))

            # Barras Capital vs. Riesgo por modelo (Matplotlib a color en ~0.04s)
            figuras_bytes_ui.extend(self._generar_barras_modelos_bytes(df_pesos, y_mensual))

            figuras_restantes = []
            if contexto.get("fig_black") is not None:
                figuras_restantes.append(("Frontera Eficiente de Black (Combinacion Convexa)", contexto["fig_black"]))
            figuras_restantes.extend([
                ("Retorno Acumulado Out-of-Sample (%)", contexto.get("fig_bt")),
                ("Curva de Drawdown Historico (%)", contexto.get("fig_dd")),
            ])
            if contexto.get("fig_pir") is not None:
                figuras_restantes.append(
                    (f"Portfolio Improvement Rule - Base: {contexto.get('modelo_pir', '')}", contexto["fig_pir"])
                )

            for titulo_r, fig_r in figuras_restantes:
                if fig_r is not None:
                    img_mpl = _render_plotly_como_mpl(fig_r, f"{clave_cache}_{titulo_r}", titulo_r)
                    figuras_bytes_ui.append((titulo_r, img_mpl))

            imagenes_png_bytes_ui = self._recopilar_imagenes_diagnostico(
                contexto, tickers_sel, str(params["start_date"]), y_mensual
            )

            tablas_ui = [
                ("Estadistica Descriptiva de Retornos Mensuales (Todos los Activos)", df_stats_todos),
                ("Asignacion de Pesos por Modelo (%)", (df_pesos * 100).round(2)),
            ]
            if contexto.get("df_metricas") is not None:
                tablas_ui.append(("Metricas de Performance Out-of-Sample", contexto["df_metricas"]))
            if contexto.get("resumen_costos_bt"):
                tablas_ui.append(
                    ("Desglose de Rotacion y Costos de Transaccion", pd.DataFrame(contexto["resumen_costos_bt"]).T)
                )

            if not tableros_todos and contexto.get("cuadro_indicadores") is not None:
                tableros_todos = {
                    modelo_tactico: {
                        "cuadro_indicadores": contexto["cuadro_indicadores"],
                        "cuadro_estrategias": contexto["cuadro_estrategias"],
                        "ruta_tablero": contexto.get("ruta_tablero"),
                        "imagen_bytes": contexto.get("tablero_bytes"),
                    }
                }

            pdf_bytes = construir_reporte_pdf(
                parametros=parametros_ui,
                views_bl=views_activas,
                figuras_plotly=[],
                figuras_bytes=figuras_bytes_ui,
                imagenes_png=[],
                imagenes_png_bytes=imagenes_png_bytes_ui,
                tablas=tablas_ui,
                distribuciones_grid=distribuciones_todos,
                donas_grid=donas_todos_modelos,
                tableros_tacticos_4=tableros_todos,
            )

            if isinstance(pdf_bytes, (bytes, bytearray)):
                pdf_final = bytes(pdf_bytes)
            elif isinstance(pdf_bytes, str) and os.path.exists(pdf_bytes):
                with open(pdf_bytes, "rb") as f_pdf:
                    pdf_final = f_pdf.read()
            else:
                pdfs_generados = glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*.pdf"), recursive=True)
                if not pdfs_generados:
                    raise RuntimeError("No se generó el archivo PDF en memoria ni en OUTPUT_DIR.")
                pdf_mas_reciente = max(pdfs_generados, key=os.path.getmtime)
                with open(pdf_mas_reciente, "rb") as f_pdf:
                    pdf_final = f_pdf.read()

            st.session_state["ultimo_reporte_pdf"] = pdf_final
            st.session_state["generar_pdf_ahora"] = False
            self.sm.limpiar_overlay()
            st.rerun()
        except Exception as e:
            st.session_state.pop("ultimo_reporte_pdf", None)
            st.session_state["generar_pdf_ahora"] = False
            self.sm.limpiar_overlay()
            st.sidebar.error(f"Error al generar PDF: {e}")
            raise

    @staticmethod
    def _aplicar_paleta_color(fig):
        fig_color = copy.deepcopy(fig)
        paleta = px.colors.qualitative.Plotly + px.colors.qualitative.D3
        fig_color.update_layout(
            template="plotly_white",
            colorway=paleta,
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(color="#222222"),
        )
        for idx, trace in enumerate(fig_color.data):
            color_idx = paleta[idx % len(paleta)]
            nombre_traza = str(getattr(trace, "name", "") or "")
            if trace.type == "pie":
                trace.marker.colors = (
                    [paleta[k % len(paleta)] for k in range(len(trace.labels))]
                    if trace.labels is not None
                    else paleta
                )
            elif trace.type in ("scatter", "scattergl"):
                if "SPY" in nombre_traza:
                    trace.line.color = "#111111"
                    trace.marker.color = "#111111"
                else:
                    line_actual = getattr(trace.line, "color", None)
                    if not line_actual or str(line_actual).lower() in ("black", "#000", "#000000"):
                        trace.line.color = color_idx

                    marker_actual = getattr(trace.marker, "color", None)
                    if not marker_actual or str(marker_actual).lower() in ("black", "#000", "#000000"):
                        if hasattr(trace, "x") and trace.x is not None and len(trace.x) > 1 and "markers" in str(
                            trace.mode or ""
                        ):
                            trace.marker.color = [paleta[k % len(paleta)] for k in range(len(trace.x))]
                        else:
                            trace.marker.color = color_idx
            elif trace.type == "bar":
                color_actual = getattr(trace.marker, "color", None)
                if not color_actual or str(color_actual).lower() in ("black", "#000", "#000000"):
                    trace.marker.color = color_idx
        return fig_color

    @staticmethod
    def _calcular_tabla_estadisticas(tickers_sel: list[str], y_mensual: pd.DataFrame) -> pd.DataFrame:
        filas = []
        for t in tickers_sel:
            if t not in y_mensual.columns:
                continue
            s = y_mensual[t].dropna()
            if s.empty:
                continue
            sk = s.skew() if len(s) > 2 else np.nan
            kt = s.kurt() if len(s) > 3 else np.nan
            filas.append({
                "Activo": t,
                "Media Mensual": f"{s.mean() * 100:.2f}%",
                "Mediana (Q2)": f"{s.median() * 100:.2f}%",
                "Desv. Estandar": f"{(s.std() if len(s) > 1 else 0.0) * 100:.2f}%",
                "Minimo": f"{s.min() * 100:.2f}%",
                "Maximo": f"{s.max() * 100:.2f}%",
                "VaR 95% (P5)": f"{np.percentile(s, 5) * 100:.2f}%",
                "Percentil 95%": f"{np.percentile(s, 95) * 100:.2f}%",
                "Asimetria": f"{sk:.3f}" if pd.notna(sk) else "N/A",
                "Curtosis": f"{kt:.3f}" if pd.notna(kt) else "N/A",
            })
        if not filas:
            return pd.DataFrame()
        return pd.DataFrame(filas).set_index("Activo")

    @staticmethod
    def _generar_barras_modelos_bytes(df_pesos: pd.DataFrame, y_mensual: pd.DataFrame) -> list[tuple[str, bytes]]:
        cov_anual = y_mensual[df_pesos.index].cov() * 12
        activos_tuple = tuple(str(a) for a in df_pesos.index)
        barras = []
        for mod_nombre in df_pesos.columns:
            w_m = df_pesos[mod_nombre].values
            vol_m = float(np.sqrt(max(float(w_m.T @ cov_anual.values @ w_m), 0.0)))
            if vol_m > 0:
                mrc_m = (cov_anual.values @ w_m) / vol_m
                rc_pct_m = (w_m * mrc_m) / vol_m * 100
            else:
                rc_pct_m = np.zeros_like(w_m, dtype=float)

            img_bytes = _render_barras_riesgo_mpl(
                mod_nombre,
                activos_tuple,
                tuple(np.round(w_m * 100, 4)),
                tuple(np.round(rc_pct_m, 4)),
            )
            barras.append((f"Capital vs. Riesgo Aportado - {mod_nombre}", img_bytes))
        return barras

    @staticmethod
    def _recopilar_imagenes_diagnostico(
        contexto: dict,
        tickers_sel: list[str],
        start_str: str,
        y_mensual: pd.DataFrame,
    ) -> list[tuple[str, bytes]]:
        """Recopila imágenes diagnósticas directamente desde bytes cacheados de la sesión actual."""
        png_riesgo = contexto.get("png_bytes_riesgo") or {}
        png_opt = contexto.get("png_bytes_opt") or {}
        imagenes: list[tuple[str, bytes]] = []

        def _leer_fallback(nombre_archivo: str) -> bytes | None:
            ruta = os.path.join(config.OUTPUT_DIR, nombre_archivo)
            if os.path.exists(ruta):
                with open(ruta, "rb") as f:
                    return f.read()
            return None

        candidatas = [
            ("Clustermap Jerarquico", png_riesgo.get("clusters") or _leer_fallback("clusters_activos.png")),
            ("Matriz de Correlacion", _render_correlacion_mpl(tuple(tickers_sel), start_str, y_mensual)),
            ("Diagnostico de Riesgo Sistematico (Beta vs. R2)", png_riesgo.get("beta_r2") or _leer_fallback("diagnostico_beta_r2.png")),
            ("Incertidumbre de Estimacion y No-Normalidad", png_riesgo.get("incertidumbre") or _leer_fallback("incertidumbre_y_no_normalidad.png")),
            ("Diagnostico de Solvencia Financiera (Altman Z-Score)", png_riesgo.get("altman")),
            ("Frontera Eficiente y Comparacion de Modelos", png_opt.get("frontera_eficiente") or _leer_fallback("frontera_eficiente.png")),
            ("Impacto de Restriccion de Ventas en Corto", png_opt.get("frontera_short") or _leer_fallback("comparacion_fronteras_short_sales.png")),
            ("Security Market Line (SML)", contexto.get("sml_png_bytes") or _leer_fallback("security_market_line.png")),
        ]
        for titulo, data_bytes in candidatas:
            if data_bytes:
                imagenes.append((titulo, data_bytes))
        return imagenes