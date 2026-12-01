from datetime import datetime
import pandas as pd
import streamlit as st
from ui.state_manager import StateManager


class SidebarView:
    """Renderiza y gestiona todos los controles interactivos de la barra lateral."""

    def __init__(self, state_manager: StateManager):
        self.sm = state_manager

    @staticmethod
    def _agregar_tickers():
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

    @staticmethod
    def _sincronizar_tickers():
        seleccionados = st.session_state.pills_tickers
        st.session_state.lista_tickers = [t for t in st.session_state.lista_tickers if t in seleccionados]

    @staticmethod
    def _agregar_candidatos():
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

    @staticmethod
    def _sincronizar_candidatos():
        seleccionados = st.session_state.pills_candidatos
        st.session_state.lista_candidatos = [t for t in st.session_state.lista_candidatos if t in seleccionados]

    def render_controles_principales(self) -> dict:
        st.sidebar.header("⚙️ Parámetros del Modelo")

        st.sidebar.markdown("**Universo de Activos (Tickers)**")
        st.sidebar.text_input(
            "Agregar tickers:",
            key="nuevo_ticker_input",
            on_change=self._agregar_tickers,
            placeholder="Ej. PLTR, BTC-USD (presiona Enter)",
            label_visibility="collapsed"
        )
        if "pills_tickers" not in st.session_state:
            st.session_state["pills_tickers"] = list(st.session_state.lista_tickers)

        tickers_sel = list(st.sidebar.pills(
            "Activos activos:",
            options=st.session_state.lista_tickers,
            selection_mode="multi",
            key="pills_tickers",
            on_change=self._sincronizar_tickers,
            label_visibility="collapsed"
        ))

        st.sidebar.markdown("**Candidatos externos**")
        st.sidebar.text_input(
            "Agregar candidatos:",
            key="nuevo_candidato_input",
            on_change=self._agregar_candidatos,
            placeholder="Ej. GLD, QQQ (presiona Enter)",
            label_visibility="collapsed"
        )
        candidatos_disp = [t for t in st.session_state.lista_candidatos if t not in tickers_sel]
        if "pills_candidatos" not in st.session_state:
            st.session_state["pills_candidatos"] = list(candidatos_disp)

        candidatos_sel = list(st.sidebar.pills(
            "Candidatos activos:",
            options=candidatos_disp,
            selection_mode="multi",
            key="pills_candidatos",
            on_change=self._sincronizar_candidatos,
            label_visibility="collapsed"
        ))

        opciones_freq = [1, 3, 6, 12]
        idx_freq = opciones_freq.index(st.session_state.freq_reb_val) if st.session_state.freq_reb_val in opciones_freq else 1

        start_date = st.sidebar.date_input("Fecha de Inicio Histórico", value=st.session_state.start_date_val)
        freq_reb = st.sidebar.selectbox("Rebalanceo (Meses)", options=opciones_freq, index=idx_freq)
        costo_bps = st.sidebar.slider("Costos de Transacción (bps)", min_value=0, max_value=30, value=st.session_state.costo_bps_val)

        st.sidebar.subheader("💰 Gestión Táctica")
        capital_total = st.sidebar.number_input("Capital Total ($)", min_value=1000, value=st.session_state.capital_total_val, step=5000)
        riesgo_pct = st.sidebar.slider(
            "Riesgo Máximo por Trade (%)", min_value=0.5, max_value=5.0,
            value=float(st.session_state.riesgo_pct_val), step=0.25
        ) / 100.0

        if len(tickers_sel) < 3:
            st.warning("⚠️ Agrega al menos 3 activos en la barra lateral para ejecutar la optimización.")
            st.stop()

        views_validas = self._render_views_bl(tickers_sel)

        return {
            "tickers_sel": tickers_sel,
            "candidatos_sel": candidatos_sel,
            "start_date": start_date,
            "freq_reb": freq_reb,
            "costo_bps": costo_bps,
            "capital_total": capital_total,
            "riesgo_pct": riesgo_pct,
            "views_validas": views_validas,
        }

    def _render_views_bl(self, tickers_sel: list[str]) -> list[dict]:
        st.sidebar.subheader("🧠 Views Black-Litterman")

        with st.sidebar.expander("➕ Crear nuevo View", expanded=True):
            tipo_view = st.radio("Tipo de View:", ["Absoluto", "Relativo"], horizontal=True, key="bl_tipo_input")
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

        views_validas = [
            v for v in st.session_state.bl_views
            if v["activo_1"] in tickers_sel and (v["tipo"] == "Absoluto" or v["activo_2"] in tickers_sel)
        ]
        st.session_state.bl_views = views_validas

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

        return views_validas

    def render_acciones_finales(self, params: dict, views_activas_finales: list[dict]):
        # Botón Guardar Configuración
        st.sidebar.markdown("---")
        st.sidebar.subheader("💾 Memoria de Parámetros")
        st.sidebar.button("Guardar Configuración", use_container_width=True, on_click=self.sm.activar_popup_guardar)

        if st.session_state.get("guardar_config_ahora", False):
            try:
                self.sm.guardar_memoria_csv(params, views_activas_finales)
                st.session_state["notif_guardado_ok"] = True
            finally:
                st.session_state["guardar_config_ahora"] = False
                self.sm.limpiar_overlay()

        if st.session_state.pop("notif_guardado_ok", False):
            st.sidebar.success("✅ Parámetros guardados en memoria.")

        # Botón Exportar PDF
        st.sidebar.markdown("---")
        st.sidebar.subheader("📄 Exportar Reporte")
        st.sidebar.button("Generar Reporte PDF Completo", use_container_width=True, on_click=self.sm.activar_popup_pdf)
        self.render_boton_descarga_pdf()

    def render_boton_descarga_pdf(self):
        pdf_data = st.session_state.get("ultimo_reporte_pdf")
        if pdf_data is not None and len(pdf_data) > 0:
            st.sidebar.success("✅ Reporte PDF listo para descargar")
            st.sidebar.download_button(
                label="⬇️ Descargar PDF Generado",
                data=bytes(pdf_data),
                file_name=f"Reporte_Cuantitativo_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                key="btn_descarga_pdf_ejecutivo",
                on_click="ignore",
                use_container_width=True,
            )