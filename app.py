import os
import glob
import inspect
import warnings
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

# Silenciar advertencias internas de cvxpy/riskfolio y evitar pestañas emergentes
warnings.filterwarnings("ignore", category=UserWarning, module="cvxpy")
pio.renderers.default = "json"

import config
from data_handler import DataHandler
from risk_diagnostics import RiskDiagnostics
from portfolio_optimizer import PortfolioOptimizer
from backtest_engine import BacktestEngine
from performance_reporter import PerformanceReporter
from tactical_trade_advisor import TacticalTradeAdvisor
from pdf_reporter import construir_reporte_pdf

# =========================================================================
# CONFIGURACIÓN DE PÁGINA
# =========================================================================
st.set_page_config(
    page_title="Dashboard Cuantitativo de Portafolios",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Plataforma Cuantitativa de Optimización & Backtesting")

# =========================================================================
# BARRA LATERAL: PARÁMETROS INTERACTIVOS (ELIMINACIÓN INMEDIATA AL CLIC)
# =========================================================================
st.sidebar.header("⚙️ Parámetros del Modelo")

if "lista_tickers" not in st.session_state:
    st.session_state.lista_tickers = list(config.TICKERS)

if "lista_candidatos" not in st.session_state:
    st.session_state.lista_candidatos = [t for t in ['GLD', 'XLP', 'XLU', 'TLT'] if t not in st.session_state.lista_tickers]

def agregar_tickers():
    raw = st.session_state.nuevo_ticker_input
    if raw:
        nuevos = [t.strip().upper() for t in raw.replace(";", ",").split(",") if t.strip()]
        actuales = list(st.session_state.get("pills_tickers", st.session_state.lista_tickers))
        for t in nuevos:
            if t not in st.session_state.lista_tickers:
                st.session_state.lista_tickers.append(t)
            if t not in actuales:
                actuales.append(t)
        st.session_state.pills_tickers = actuales
        st.session_state.nuevo_ticker_input = ""

def sincronizar_tickers():
    seleccionados = st.session_state.pills_tickers
    st.session_state.lista_tickers = [t for t in st.session_state.lista_tickers if t in seleccionados]

def agregar_candidatos():
    raw = st.session_state.nuevo_candidato_input
    if raw:
        nuevos = [t.strip().upper() for t in raw.replace(";", ",").split(",") if t.strip()]
        actuales = list(st.session_state.get("pills_candidatos", st.session_state.lista_candidatos))
        for t in nuevos:
            if t not in st.session_state.lista_candidatos and t not in st.session_state.lista_tickers:
                st.session_state.lista_candidatos.append(t)
            if t not in actuales and t not in st.session_state.lista_tickers:
                actuales.append(t)
        st.session_state.pills_candidatos = actuales
        st.session_state.nuevo_candidato_input = ""

def sincronizar_candidatos():
    seleccionados = st.session_state.pills_candidatos
    st.session_state.lista_candidatos = [t for t in st.session_state.lista_candidatos if t in seleccionados]

st.sidebar.markdown("**Universo de Activos (Tickers)**")
st.sidebar.text_input(
    "Agregar tickers:",
    key="nuevo_ticker_input",
    on_change=agregar_tickers,
    placeholder="Ej. PLTR, BTC-USD (presiona Enter)",
    label_visibility="collapsed"
)
tickers_sel = list(st.sidebar.pills(
    "Activos activos:",
    options=st.session_state.lista_tickers,
    default=st.session_state.lista_tickers,
    selection_mode="multi",
    key="pills_tickers",
    on_change=sincronizar_tickers,
    label_visibility="collapsed"
))

st.sidebar.markdown("**Candidatos externos**")
st.sidebar.text_input(
    "Agregar candidatos:",
    key="nuevo_candidato_input",
    on_change=agregar_candidatos,
    placeholder="Ej. GLD, QQQ (presiona Enter)",
    label_visibility="collapsed"
)
candidatos_disponibles = [t for t in st.session_state.lista_candidatos if t not in tickers_sel]
candidatos_sel = list(st.sidebar.pills(
    "Candidatos activos:",
    options=candidatos_disponibles,
    default=candidatos_disponibles,
    selection_mode="multi",
    key="pills_candidatos",
    on_change=sincronizar_candidatos,
    label_visibility="collapsed"
))

start_date = st.sidebar.date_input("Fecha de Inicio Histórico", value=pd.to_datetime(config.START_DATE))
freq_reb = st.sidebar.selectbox("Rebalanceo (Meses)", options=[1, 3, 6, 12], index=1)
costo_bps = st.sidebar.slider("Costos de Transacción (bps)", min_value=0, max_value=30, value=config.COSTO_BPS)

st.sidebar.subheader("💰 Gestión Táctica")
capital_total = st.sidebar.number_input("Capital Total ($)", min_value=1000, value=100000, step=5000)
riesgo_pct = st.sidebar.slider("Riesgo Máximo por Trade (%)", min_value=0.5, max_value=5.0, value=1.0,
                               step=0.25) / 100.0

if len(tickers_sel) < 3:
    st.warning("⚠️ Agrega al menos 3 activos en la barra lateral para ejecutar la optimización.")
    st.stop()

# =========================================================================
# 🧠 VIEWS BLACK-LITTERMAN DINÁMICOS Y PERSONALIZABLES
# =========================================================================
st.sidebar.subheader("🧠 Views Black-Litterman")

if "bl_views" not in st.session_state:
    st.session_state.bl_views = [
        {"tipo": "Absoluto", "activo_1": "NVDA", "activo_2": "-", "retorno": 18.0},
        {"tipo": "Absoluto", "activo_1": "MSFT", "activo_2": "-", "retorno": 14.0},
        {"tipo": "Relativo", "activo_1": "AMD",  "activo_2": "QCOM", "retorno": 5.0},
    ]

with st.sidebar.expander("➕ Crear nuevo View", expanded=False):
    tipo_view = st.radio(
        "Tipo de View:",
        ["Absoluto", "Relativo"],
        horizontal=True,
        key="bl_tipo_input"
    )
    act_1 = st.selectbox("Activo Principal:", tickers_sel, key="bl_act1_input")

    if tipo_view == "Relativo":
        opciones_act2 = [t for t in tickers_sel if t != act_1]
        act_2 = st.selectbox("Supera a (Activo 2):", opciones_act2, key="bl_act2_input")
        ret_val = st.slider("Spread Esperado Anual (%)", -30.0, 50.0, 5.0, step=0.5, key="bl_ret_rel")
    else:
        act_2 = "-"
        ret_val = st.slider("Retorno Esperado Anual (%)", -20.0, 60.0, 15.0, step=0.5, key="bl_ret_abs")

    if st.button("Agregar View", width="stretch"):
        st.session_state.bl_views.append({
            "tipo": tipo_view,
            "activo_1": act_1,
            "activo_2": act_2,
            "retorno": ret_val
        })
        st.rerun()

# Filtrar views cuyos activos sigan presentes en tickers_sel
views_validas = [
    v for v in st.session_state.bl_views
    if v["activo_1"] in tickers_sel and (v["tipo"] == "Absoluto" or v["activo_2"] in tickers_sel)
]
st.session_state.bl_views = views_validas

# Mostrar views activas con botón individual para eliminar
if not views_validas:
    st.sidebar.caption("Sin views activos (Black-Litterman usará solo equilibrio de mercado).")
else:
    for idx, v in enumerate(views_validas):
        col_txt, col_del = st.sidebar.columns([0.82, 0.18])
        if v["tipo"] == "Absoluto":
            col_txt.markdown(f"• **{v['activo_1']}**: `{v['retorno']:+.1f}%`")
        else:
            col_txt.markdown(f"• **{v['activo_1']} - {v['activo_2']}**: `{v['retorno']:+.1f}%`")
        if col_del.button("✕", key=f"del_view_{idx}", help="Eliminar view"):
            st.session_state.bl_views.pop(idx)
            st.rerun()


# =========================================================================
# FUNCIONES AUXILIARES: MOSTRAR GRÁFICOS NATIVOS GUARDADOS POR TUS CLASES (.PNG)
# =========================================================================
def mostrar_pngs_filtrados(palabras_clave: list[str], titulo_expander: str):
    """Busca recursivamente y renderiza en columnas los gráficos PNG en OUTPUT_DIR."""
    archivos = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*.png"), recursive=True))
    seleccionados = [
        f for f in archivos
        if any(k.lower() in os.path.basename(f).lower() for k in palabras_clave)
    ]
    if seleccionados:
        with st.expander(titulo_expander, expanded=False):
            cols = st.columns(2)
            for idx, ruta in enumerate(seleccionados):
                nombre_limpio = os.path.basename(ruta).replace(".png", "").replace("_", " ").title()
                cols[idx % 2].image(ruta, caption=nombre_limpio, width="stretch")


def mostrar_pngs_individuales_colapsados(palabras_clave: list[str], icono: str = "📈"):
    """Renderiza cada gráfico PNG coincidente en su propia sección colapsada y a ancho completo."""
    archivos = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*.png"), recursive=True))
    seleccionados = [
        f for f in archivos
        if any(k.lower() in os.path.basename(f).lower() for k in palabras_clave)
    ]
    for ruta in seleccionados:
        nombre_limpio = os.path.basename(ruta).replace(".png", "").replace("_", " ").title()
        with st.expander(f"{icono} {nombre_limpio}", expanded=False):
            st.image(ruta, width="stretch")


# =========================================================================
# DESCARGA Y CACHÉ DE DATOS (RECARGA AUTOMÁTICA AL CAMBIAR TICKERS)
# =========================================================================
@st.cache_data(ttl=3600, show_spinner="Descargando y actualizando datos históricos desde Yahoo Finance...")
def cargar_datos(tickers_tuple, benchmark, start):
    tickers_list = list(tickers_tuple)
    dh = DataHandler(tickers=tickers_list, benchmark=benchmark, start_date=str(start))
    y_d, spy_d = dh.obtener_retornos_diarios()
    y_m = dh.obtener_retornos_mensuales()
    return dh, y_d, spy_d, y_m


try:
    dh, y_diario, spy_diario, y_mensual = cargar_datos(tuple(tickers_sel), config.BENCHMARK, start_date)
except Exception as e:
    st.error(f"❌ Error al descargar datos para alguno de los tickers ingresados ({tickers_sel}). Verifica que existan en Yahoo Finance. Detalle: {e}")
    st.stop()

# Sincronizar tickers válidos efectivamente descargados
tickers_validos = [t for t in tickers_sel if t in y_mensual.columns]
if len(tickers_validos) < len(tickers_sel):
    faltantes = set(tickers_sel) - set(tickers_validos)
    st.warning(f"⚠️ No se encontraron datos suficientes para: {', '.join(faltantes)}. Se omitirán del cálculo.")
tickers_sel = tickers_validos

# Construcción dinámica de matrices P y Q según los views personalizados
views_activas_finales = [
    v for v in views_validas
    if v["activo_1"] in tickers_sel and (v["tipo"] == "Absoluto" or v["activo_2"] in tickers_sel)
]

filas_p, valores_q = [], []
for v in views_activas_finales:
    fila = {t: 0.0 for t in tickers_sel}
    fila[v["activo_1"]] = 1.0
    if v["tipo"] == "Relativo":
        fila[v["activo_2"]] = -1.0
    filas_p.append([fila[t] for t in tickers_sel])
    valores_q.append((v["retorno"] / 100.0) / 12.0)

P = pd.DataFrame(filas_p, columns=tickers_sel) if filas_p else None
Q = pd.DataFrame(valores_q) if valores_q else None

# =========================================================================
# PESTAÑAS PRINCIPALES DEL DASHBOARD
# =========================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Riesgo & Diagnóstico",
    "2️⃣ Optimización Estática",
    "3️⃣ Backtesting Out-of-Sample",
    "4️⃣ Mesa Táctica & Ejecución"
])

# -------------------------------------------------------------------------
# TAB 1: DIAGNÓSTICO DE RIESGO, DISTRIBUCIONES Y CLUSTERING
# -------------------------------------------------------------------------
with tab1:
    diag = RiskDiagnostics(y_diario=y_diario, y_mensual=y_mensual, output_dir=config.OUTPUT_DIR)

    # Ejecutar métodos gráficos nativos de RiskDiagnostics (incluyendo distribuciones y Z-Score)
    for metodo_diag in [
        'generar_todos_graficos',
        'graficar_estadisticas_descriptivas',
        'graficar_altman_z_score',
        'graficar_z_score',
        'graficar_clustermap',
        'graficar_correlaciones_y_clusters',
        'graficar_riesgo_retorno',
        'graficar_volatilidad_movil'
    ]:
        if hasattr(diag, metodo_diag):
            try:
                fn = getattr(diag, metodo_diag)
                if 'abrir_navegador' in inspect.signature(fn).parameters:
                    fn(abrir_navegador=False)
                else:
                    fn()
            except Exception:
                pass

    st.subheader("Mapa de Rentabilidad vs. Riesgo Anualizado")
    df_rr = pd.DataFrame({
        'Retorno Anual (%)': y_diario.mean() * 252 * 100,
        'Volatilidad Anual (%)': y_diario.std() * np.sqrt(252) * 100
    })
    fig_rr = px.scatter(
        df_rr, x='Volatilidad Anual (%)', y='Retorno Anual (%)',
        text=df_rr.index, color=df_rr.index
    )
    fig_rr.update_traces(textposition='top center', marker=dict(size=12))
    fig_rr.update_layout(template='plotly_white', height=480, showlegend=False)
    st.plotly_chart(fig_rr, width="stretch")

    st.subheader("Volatilidad Móvil Anualizada (Ventana 22 días)")
    vol_movil = y_diario.rolling(config.VENTANA_VOL_DIAS).std() * np.sqrt(252) * 100
    fig_vol = px.line(vol_movil, labels={'value': 'Volatilidad (%)', 'index': 'Fecha'})
    fig_vol.update_layout(template='plotly_white', height=380)
    st.plotly_chart(fig_vol, width="stretch")

    st.subheader("Diagnóstico de Estabilidad de Matriz de Covarianza (Benninga)")
    st.dataframe(diag.diagnosticar_matriz_covarianza(ventana_meses=None), width="stretch")

    # Sección de Distribuciones Gaussianas (Campana Real vs. VaR 95%) + Cuadro Estadístico
    st.subheader("Distribuciones de Retornos Mensuales (Campana Real vs. VaR 95%)")
    activo_dist = st.selectbox("Selecciona activo para ver su distribución:", tickers_sel, key="dist_activo")
    serie_dist = y_mensual[activo_dist].dropna()
    ruta_hist = os.path.join(config.OUTPUT_DIR, "distribuciones", f"histograma_{activo_dist}.png")

    if os.path.exists(ruta_hist):
        st.image(ruta_hist, caption=f"Distribución Mensual - {activo_dist}", width="stretch")
    else:
        ret_pct = serie_dist * 100
        media_v = ret_pct.mean()
        mediana_v = ret_pct.median()
        var95_v = np.percentile(ret_pct, 5)

        fig_hist = go.Figure(go.Histogram(
            x=ret_pct, nbinsx=15, marker_color='#66bb6a',
            marker_line_color='black', marker_line_width=1, name='Frecuencia'
        ))
        fig_hist.add_vline(x=media_v, line_width=2, line_color="#1f77b4",
                           annotation_text=f"Media: {media_v:.2f}%", annotation_position="top right")
        fig_hist.add_vline(x=mediana_v, line_width=2, line_dash="dash", line_color="#ff9800",
                           annotation_text=f"Mediana: {mediana_v:.2f}%", annotation_position="top left")
        fig_hist.add_vline(x=var95_v, line_width=2, line_dash="dot", line_color="#d32f2f",
                           annotation_text=f"VaR 95%: {var95_v:.2f}%", annotation_position="bottom left")
        fig_hist.update_layout(
            title=f"Histograma de Retornos Mensuales - {activo_dist}",
            xaxis_title="Retorno Mensual (%)", yaxis_title="Frecuencia (Meses)",
            template="plotly_white", height=420, showlegend=False
        )
        st.plotly_chart(fig_hist, width="stretch")

    # Cuadro de Estadística Descriptiva del activo seleccionado
    df_stats_dist = pd.DataFrame({
        "Media Mensual": [f"{serie_dist.mean() * 100:.2f}%"],
        "Mediana (Q2)": [f"{serie_dist.median() * 100:.2f}%"],
        "Desv. Estándar": [f"{serie_dist.std() * 100:.2f}%"],
        "Mínimo": [f"{serie_dist.min() * 100:.2f}%"],
        "Máximo": [f"{serie_dist.max() * 100:.2f}%"],
        "Percentil 5% (VaR 95%)": [f"{np.percentile(serie_dist, 5) * 100:.2f}%"],
        "Percentil 95%": [f"{np.percentile(serie_dist, 95) * 100:.2f}%"],
        "Asimetría (Skew)": [f"{serie_dist.skew():.3f}"],
        "Curtosis (Excess)": [f"{serie_dist.kurt():.3f}"]
    }, index=[activo_dist])

    st.markdown(f"**Estadística Descriptiva de Retornos Mensuales — {activo_dist}**")
    st.dataframe(df_stats_dist, width="stretch")

    # 1. Clustermap jerárquico y Matriz de Correlación (encima de Beta vs. R2)
    mostrar_pngs_filtrados(
        palabras_clave=["cluster", "correlacion"],
        titulo_expander="🖼️ Clustermap Jerárquico y Matriz de Correlación"
    )

    # 2. Diagnóstico Beta y R2 en sección colapsable a ancho completo
    archivos_beta = glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*beta*.png"), recursive=True)
    if archivos_beta:
        with st.expander("📊 Diagnóstico de Riesgo Sistemático (Beta vs. R² contra SPY)", expanded=False):
            st.image(archivos_beta[0], width="stretch")

    # 3. Incertidumbre y No-Normalidad en sección colapsable a ancho completo
    archivos_incert = glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*incertidumbre*.png"), recursive=True)
    if archivos_incert:
        with st.expander("📐 Incertidumbre de Estimación y Diagnóstico de No-Normalidad", expanded=False):
            st.image(archivos_incert[0], width="stretch")

    # 4. Altman Z-Score (Solvencia Financiera) en sección colapsable a ancho completo
    archivos_zscore = [
        f for f in glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*.png"), recursive=True)
        if any(k in os.path.basename(f).lower() for k in ["altman", "z_score", "zscore"])
    ]
    if archivos_zscore:
        with st.expander("🏦 Diagnóstico de Solvencia Financiera (Altman Z-Score)", expanded=False):
            st.image(archivos_zscore[0], width="stretch")

# -------------------------------------------------------------------------
# TAB 2: OPTIMIZACIÓN ESTÁTICA Y CONTRIBUCIÓN DE RIESGO
# -------------------------------------------------------------------------
with tab2:
    st.subheader("Comparación de Asignación de Pesos por Modelo")
    opt = PortfolioOptimizer(
        y_mensual=y_mensual,
        rf_mensual=config.RF_MENSUAL,
        output_dir=config.OUTPUT_DIR
    )
    df_pesos = opt.comparar_y_exportar_modelos(P=P, Q=Q)
    st.dataframe((df_pesos * 100).round(2).astype(str) + '%', width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        modelo_dona = st.selectbox("Selecciona modelo para visualizar distribución:", df_pesos.columns)
        serie_sel = df_pesos[modelo_dona][df_pesos[modelo_dona] > 0.005]
        fig_pie = px.pie(
            values=serie_sel.values, names=serie_sel.index, hole=0.45,
            title=f"Pesos de Capital (%) - {modelo_dona}"
        )
        st.plotly_chart(fig_pie, width="stretch")

    with col_b:
        cov_anual = y_mensual.cov() * 12
        w_vec = df_pesos[modelo_dona].values
        vol_port = np.sqrt(w_vec.T @ cov_anual.values @ w_vec)
        mrc = (cov_anual.values @ w_vec) / vol_port
        rc_pct = (w_vec * mrc) / vol_port * 100

        df_rc = pd.DataFrame({
            'Activo': df_pesos.index,
            'Peso Capital (%)': w_vec * 100,
            'Contribución al Riesgo (%)': rc_pct
        })
        fig_rc = px.bar(
            df_rc, x='Activo', y=['Peso Capital (%)', 'Contribución al Riesgo (%)'],
            barmode='group', title=f"Capital vs. Riesgo Aportado - {modelo_dona}"
        )
        fig_rc.update_layout(template='plotly_white')
        st.plotly_chart(fig_rc, width="stretch")

    # Cada gráfica de Frontera Eficiente / Optimización en su propia sección colapsada a ancho completo
    mostrar_pngs_individuales_colapsados(
        palabras_clave=["frontera", "frontier", "pesos", "weights", "risk_contrib", "optimizacion"],
        icono="📈"
    )

    # Portfolio Improvement Rule: Exceso sobre Retorno Requerido (Delta Sharpe) con Candidatos Externos
    with st.expander("🔍 Portfolio Improvement Rule: Exceso sobre Retorno Requerido (Δ Sharpe)", expanded=False):
        if not candidatos_sel:
            st.info("Escribe al menos un ticker en **Candidatos externos** en la barra lateral para evaluar su impacto.")
        else:
            modelo_pir = st.selectbox("Cartera base a evaluar:", df_pesos.columns, key="pir_modelo_base")

            @st.cache_data(ttl=3600, show_spinner="Descargando datos de candidatos externos...")
            def cargar_retornos_candidatos(cands_tuple, start):
                dh_cand = DataHandler(tickers=list(cands_tuple), benchmark=config.BENCHMARK, start_date=str(start))
                return dh_cand.obtener_retornos_mensuales()

            try:
                y_m_cand = cargar_retornos_candidatos(tuple(candidatos_sel), start_date)
                cands_validos = [c for c in candidatos_sel if c in y_m_cand.columns]

                if not cands_validos:
                    st.warning("⚠️ No se encontraron datos válidos para los candidatos externos ingresados.")
                else:
                    idx_comun = y_mensual.index.intersection(y_m_cand.index)
                    y_base_al = y_mensual.loc[idx_comun]
                    y_cand_al = y_m_cand.loc[idx_comun]

                    w_base = df_pesos[modelo_pir].values
                    ret_port_m = y_base_al.values @ w_base
                    var_port_m = np.var(ret_port_m, ddof=1)
                    mu_port_anual = np.mean(ret_port_m) * 12.0
                    rf_anual = config.RF_ANUAL

                    resultados_pir = []
                    for cand in cands_validos:
                        r_cand_m = y_cand_al[cand].values
                        mu_cand_anual = np.mean(r_cand_m) * 12.0
                        cov_cand_port = np.cov(r_cand_m, ret_port_m, ddof=1)[0, 1]
                        beta_cand_port = cov_cand_port / var_port_m
                        retorno_requerido = rf_anual + beta_cand_port * (mu_port_anual - rf_anual)
                        exceso_pct = (mu_cand_anual - retorno_requerido) * 100.0
                        resultados_pir.append({
                            'Candidato': cand,
                            'Exceso (%)': exceso_pct
                        })

                    df_pir = pd.DataFrame(resultados_pir).sort_values(by='Exceso (%)', ascending=True)
                    colores = ['#d9534f' if x < 0 else '#4cae4c' for x in df_pir['Exceso (%)']]
                    etiquetas = [f"{x:+.2f}%" for x in df_pir['Exceso (%)']]

                    fig_pir = go.Figure(go.Bar(
                        x=df_pir['Exceso (%)'],
                        y=df_pir['Candidato'],
                        orientation='h',
                        marker=dict(color=colores, line=dict(color='black', width=1)),
                        text=etiquetas,
                        textposition='outside',
                        textfont=dict(size=13, color='black', family='Arial Black')
                    ))

                    rango_max = max(abs(df_pir['Exceso (%)']).max() * 1.25, 5.0)
                    fig_pir.add_vline(x=0, line_width=1.5, line_color="black")
                    fig_pir.update_layout(
                        title=dict(
                            text=f"Portfolio Improvement Rule: Exceso sobre Retorno Requerido (Δ Sharpe) — Base: {modelo_pir}",
                            x=0.5, xanchor='center'
                        ),
                        xaxis_title="Exceso sobre Umbral CAPM vs. Cartera Base (%)",
                        yaxis_title="Candidatos Externos",
                        xaxis=dict(range=[-rango_max, rango_max], showgrid=True, gridcolor='rgba(200,200,200,0.4)'),
                        template="plotly_white",
                        height=max(320, len(df_pir) * 65 + 120)
                    )
                    st.plotly_chart(fig_pir, width="stretch")
            except Exception as e:
                st.error(f"❌ Error al evaluar candidatos externos: {e}")

# -------------------------------------------------------------------------
# TAB 3: BACKTESTING OUT-OF-SAMPLE Y MÉTRICAS DE RIESGO
# -------------------------------------------------------------------------
with tab3:
    st.subheader("Simulación Histórica Out-of-Sample (Neto de Costos)")
    bt = BacktestEngine(y_diario=y_diario, y_mensual=y_mensual, optimizer=opt, costo_bps=costo_bps)

    with st.spinner("Ejecutando simulación rolling window..."):
        ret_rp = bt.ejecutar_backtest(modelo='RP', freq_meses=freq_reb)
        ret_min = bt.ejecutar_backtest(modelo='MinRisk', freq_meses=freq_reb)
        ret_ew = bt.calcular_equal_weight(freq_meses=freq_reb)
        estrategias = {'Risk Parity': ret_rp, 'Min Risk': ret_min, 'Equal Weight': ret_ew}

        if P is not None and Q is not None:
            ret_bl = bt.ejecutar_backtest(modelo='BL', freq_meses=freq_reb, P=P, Q=Q)
            estrategias['Black-Litterman'] = ret_bl

    spy_alineado = spy_diario.loc[ret_rp.index]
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

    rep = PerformanceReporter(
        estrategias=estrategias,
        benchmark=spy_diario,
        rf_anual=config.RF_ANUAL,
        output_dir=config.OUTPUT_DIR
    )
    rep.generar_reporte_completo()

    ruta_excel = os.path.join(config.OUTPUT_DIR, 'reporte_performance_backtest.xlsx')
    if os.path.exists(ruta_excel):
        df_metricas = pd.read_excel(ruta_excel, index_col=0)
        st.dataframe(df_metricas, width="stretch")

    if bt.resumen_costos:
        st.markdown("**Desglose de Rotación (Turnover) y Costos de Transacción Aplicados**")
        st.dataframe(pd.DataFrame(bt.resumen_costos).T, width="stretch")

    # Security Market Line (SML) en sección colapsable a ancho completo
    archivos_sml = glob.glob(os.path.join(config.OUTPUT_DIR, "**", "*security_market_line*.png"), recursive=True)
    if archivos_sml:
        with st.expander("📈 Evaluación de Eficiencia Ex-Post: Security Market Line (SML)", expanded=True):
            st.image(archivos_sml[0], width="stretch")

# -------------------------------------------------------------------------
# TAB 4: MESA TÁCTICA Y EJECUCIÓN
# -------------------------------------------------------------------------
with tab4:
    st.subheader("Dimensionamiento de Posición y Señales Técnicas")
    modelo_tactico = st.selectbox("Cartera base para ejecución táctica:", df_pesos.columns, key="tactico")

    import yfinance as yf


    @st.cache_data(ttl=3600, show_spinner="Descargando datos OHLCV para análisis técnico...")
    def cargar_ohlc_tactico(tickers_tuple, benchmark):
        return yf.download(list(tickers_tuple) + [benchmark], period="14mo", auto_adjust=True, progress=False)


    ohlc = cargar_ohlc_tactico(tuple(tickers_sel), config.BENCHMARK)

    advisor = TacticalTradeAdvisor(
        capital_total=capital_total,
        riesgo_por_trade=riesgo_pct
    )

    cuadro_indicadores, cuadro_estrategias = advisor.generar_cuadros_decision(
        precios_close=ohlc['Close'][tickers_sel],
        precios_high=ohlc['High'][tickers_sel],
        precios_low=ohlc['Low'][tickers_sel],
        precios_volume=ohlc['Volume'][tickers_sel],
        spy_close=ohlc['Close'][config.BENCHMARK],
        pesos_framework=df_pesos[modelo_tactico]
    )

    advisor.graficar_tablero_decision(
        cuadro_indicadores=cuadro_indicadores,
        cuadro_estrategias=cuadro_estrategias,
        pesos_modelo=df_pesos[modelo_tactico],
        nombre_modelo=modelo_tactico,
        output_dir=config.OUTPUT_DIR
    )

    nombre_png = f"tablero_decision_{modelo_tactico.lower()}.png"
    ruta_tablero = os.path.join(config.OUTPUT_DIR, "tableros_decision", nombre_png)
    if not os.path.exists(ruta_tablero):
        ruta_tablero = os.path.join(config.OUTPUT_DIR, nombre_png)

    if os.path.exists(ruta_tablero):
        st.image(
            ruta_tablero,
            caption=f"Tablero Táctico Completo — Modelo: {modelo_tactico} (Capital Base: ${capital_total:,.0f})",
            width="stretch"
        )
    else:
        st.warning(f"No se encontró {nombre_png} en {config.OUTPUT_DIR}/tableros_decision/.")

    with st.expander("📋 Ver Tablas Detalladas de Indicadores y Estrategias", expanded=True):
        st.markdown("**Cuadro 1: Indicadores Técnicos y Veredicto**")
        st.dataframe(cuadro_indicadores, width="stretch")
        st.markdown("**Cuadro 2: Estrategias de Entrada y Consenso Final**")
        st.dataframe(cuadro_estrategias, width="stretch")

# =========================================================================
# 📄 EXPORTACIÓN INSTANTÁNEA DE TODA LA UI A REPORTE PDF
# =========================================================================
st.sidebar.markdown("---")
st.sidebar.subheader("📄 Exportar Reporte")

if st.sidebar.button("Generar Reporte PDF Completo", width="stretch"):
    with st.spinner("Capturando gráficas, tablas y tablero táctico en PDF..."):
        parametros_ui = {
            "Universo de Activos": ", ".join(tickers_sel),
            "Candidatos Externos": ", ".join(candidatos_sel) if candidatos_sel else "Ninguno",
            "Fecha Inicio Historico": str(start_date),
            "Frecuencia Rebalanceo": f"{freq_reb} meses",
            "Costos de Transaccion": f"{costo_bps} bps",
            "Capital Total": f"${capital_total:,.0f}",
            "Riesgo Maximo por Trade": f"{riesgo_pct * 100:.2f}% (${capital_total * riesgo_pct:,.0f})",
            "Modelo Seleccionado (Tab 2)": modelo_dona,
            "Modelo Tactico (Tab 4)": modelo_tactico,
        }

        figuras_ui = [
            ("Mapa de Rentabilidad vs. Riesgo Anualizado", fig_rr),
            ("Volatilidad Movil Anualizada (22 dias)", fig_vol),
            (f"Pesos de Capital (%) - {modelo_dona}", fig_pie),
            (f"Capital vs. Riesgo Aportado - {modelo_dona}", fig_rc),
            ("Retorno Acumulado Out-of-Sample (%)", fig_bt),
            ("Curva de Drawdown Historico (%)", fig_dd),
        ]
        if "fig_hist" in locals():
            figuras_ui.insert(2, (f"Histograma de Retornos Mensuales - {activo_dist}", fig_hist))
        if "fig_pir" in locals():
            figuras_ui.insert(5, (f"Portfolio Improvement Rule - Base: {modelo_pir}", fig_pir))

        imagenes_png_ui = []
        if os.path.exists(ruta_hist):
            imagenes_png_ui.append((f"Distribucion Mensual - {activo_dist}", ruta_hist))
        for clave, titulo_png in [
            ("cluster", "Clustermap Jerarquico"),
            ("correlacion", "Matriz de Correlacion"),
            ("beta", "Diagnostico de Riesgo Sistematico (Beta vs. R2)"),
            ("incertidumbre", "Incertidumbre de Estimacion y No-Normalidad"),
            ("altman", "Diagnostico de Solvencia Financiera (Altman Z-Score)"),
            ("frontera", "Frontera Eficiente"),
            ("security_market_line", "Security Market Line (SML)"),
        ]:
            encontrados = glob.glob(os.path.join(config.OUTPUT_DIR, "**", f"*{clave}*.png"), recursive=True)
            if encontrados:
                imagenes_png_ui.append((titulo_png, encontrados[0]))
        if os.path.exists(ruta_tablero):
            imagenes_png_ui.append((f"Tablero Tactico Completo - {modelo_tactico}", ruta_tablero))

        tablas_ui = [
            (f"Estadistica Descriptiva ({activo_dist})", df_stats_dist),
            ("Asignacion de Pesos por Modelo (%)", (df_pesos * 100).round(2)),
        ]
        if "df_metricas" in locals():
            tablas_ui.append(("Metricas de Performance Out-of-Sample", df_metricas))
        if bt.resumen_costos:
            tablas_ui.append(("Desglose de Rotacion y Costos de Transaccion", pd.DataFrame(bt.resumen_costos).T))
        tablas_ui.append((f"Cuadro 1: Indicadores Tecnicos ({modelo_tactico})", cuadro_indicadores))
        tablas_ui.append((f"Cuadro 2: Estrategias y Consenso ({modelo_tactico})", cuadro_estrategias))

        pdf_bytes = construir_reporte_pdf(
            parametros=parametros_ui,
            views_bl=views_activas_finales,
            figuras_plotly=figuras_ui,
            imagenes_png=imagenes_png_ui,
            tablas=tablas_ui
        )
        st.session_state["ultimo_reporte_pdf"] = pdf_bytes

if "ultimo_reporte_pdf" in st.session_state:
    st.sidebar.download_button(
        label="⬇️ Descargar PDF Generado",
        data=st.session_state["ultimo_reporte_pdf"],
        file_name=f"Reporte_Cuantitativo_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
        mime="application/pdf",
        width="stretch"
    )