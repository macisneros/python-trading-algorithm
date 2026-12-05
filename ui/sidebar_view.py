from datetime import datetime
import streamlit as st
import config
from ui.state_manager import StateManager


class SidebarView:
    """Renderiza y gestiona todos los controles interactivos de la barra lateral."""

    _CLAVES_WIDGET_PARAMS = (
        "ms_method_cov",
        "ms_permitir_cortos",
        "ms_ventana_meses",
        "mr_method_cov",
        "mr_permitir_cortos",
        "mr_ventana_meses",
        "rp_method_cov",
        "rp_ventana_meses",
        "bl_method_cov",
        "bl_emrp_pct",
        "bl_ventana_meses",
    )

    def __init__(self, state_manager: StateManager):
        self.sm = state_manager

    @classmethod
    def _aplicar_valores_pendientes(cls):
        """Aplica valores restaurados desde memoria antes de crear los widgets de Streamlit."""
        for base_key in cls._CLAVES_WIDGET_PARAMS:
            pending_key = f"_mem_{base_key}"
            if pending_key in st.session_state:
                st.session_state[base_key] = st.session_state.pop(pending_key)

    @staticmethod
    def _agregar_tickers():
        raw = st.session_state.nuevo_ticker_input
        if raw:
            nuevos = [t.strip().upper() for t in raw.replace(";", ",").split(",") if t.strip()]
            actuales = list(st.session_state.get("pills_tickers") or st.session_state.lista_tickers)
            for t in nuevos:
                if t not in st.session_state.lista_tickers:
                    st.session_state.lista_tickers.append(t)
                if t not in actuales:
                    actuales.append(t)
                if t in st.session_state.lista_candidatos:
                    st.session_state.lista_candidatos = [c for c in st.session_state.lista_candidatos if c != t]
            if "pills_candidatos" in st.session_state and st.session_state.pills_candidatos is not None:
                st.session_state.pills_candidatos = [
                    c for c in st.session_state.pills_candidatos if c not in nuevos
                ]
            st.session_state.pills_tickers = actuales
            st.session_state.nuevo_ticker_input = ""

    @staticmethod
    def _sincronizar_tickers():
        seleccionados = st.session_state.get("pills_tickers") or []
        st.session_state.lista_tickers = [t for t in st.session_state.lista_tickers if t in seleccionados]

    @staticmethod
    def _agregar_candidatos():
        raw = st.session_state.nuevo_candidato_input
        if raw:
            nuevos = [t.strip().upper() for t in raw.replace(";", ",").split(",") if t.strip()]
            actuales = list(st.session_state.get("pills_candidatos") or st.session_state.lista_candidatos)
            for t in nuevos:
                if t not in st.session_state.lista_candidatos and t not in st.session_state.lista_tickers:
                    st.session_state.lista_candidatos.append(t)
                if t not in actuales and t not in st.session_state.lista_tickers:
                    actuales.append(t)
            st.session_state.pills_candidatos = actuales
            st.session_state.nuevo_candidato_input = ""

    @staticmethod
    def _sincronizar_candidatos():
        seleccionados = st.session_state.get("pills_candidatos") or []
        st.session_state.lista_candidatos = [t for t in st.session_state.lista_candidatos if t in seleccionados]

    def render_controles_principales(self) -> dict:
        self._aplicar_valores_pendientes()

        st.sidebar.header("⚙️ Configuracion")

        st.sidebar.markdown("**Universo de Activos (Tickers)**")
        st.sidebar.text_input(
            "Agregar tickers:",
            key="nuevo_ticker_input",
            on_change=self._agregar_tickers,
            placeholder="Ej. PLTR, BTC-USD (presiona Enter)",
            label_visibility="collapsed",
            help="Escribe uno o más tickers separados por coma y presiona Enter para añadirlos al universo."
        )
        if "pills_tickers" not in st.session_state:
            st.session_state["pills_tickers"] = list(st.session_state.lista_tickers)
        else:
            st.session_state["pills_tickers"] = [
                t for t in (st.session_state["pills_tickers"] or [])
                if t in st.session_state.lista_tickers
            ]

        tickers_sel = list(st.sidebar.pills(
            "Activos activos:",
            options=st.session_state.lista_tickers,
            selection_mode="multi",
            key="pills_tickers",
            on_change=self._sincronizar_tickers,
            label_visibility="collapsed",
            help="Activa o desactiva tickers del portafolio principal (mínimo 3 activos)."
        ) or [])

        st.sidebar.markdown("**Candidatos externos**")
        st.sidebar.text_input(
            "Agregar candidatos:",
            key="nuevo_candidato_input",
            on_change=self._agregar_candidatos,
            placeholder="Ej. GLD, QQQ (presiona Enter)",
            label_visibility="collapsed",
            help="Agrega activos externos para evaluar si mejoran el Sharpe mediante Portfolio Improvement Rule."
        )
        candidatos_disp = [t for t in st.session_state.lista_candidatos if t not in tickers_sel]
        if "pills_candidatos" not in st.session_state:
            st.session_state["pills_candidatos"] = list(candidatos_disp)
        else:
            st.session_state["pills_candidatos"] = [
                t for t in (st.session_state["pills_candidatos"] or [])
                if t in candidatos_disp
            ]

        candidatos_sel = list(st.sidebar.pills(
            "Candidatos activos:",
            options=candidatos_disp,
            selection_mode="multi",
            key="pills_candidatos",
            on_change=self._sincronizar_candidatos,
            label_visibility="collapsed",
            help="Selecciona los candidatos externos que se evaluarán en la sección PIR."
        ) or [])

        opciones_freq = [1, 3, 6, 12]
        idx_freq = opciones_freq.index(st.session_state.freq_reb_val) if st.session_state.freq_reb_val in opciones_freq else 1

        start_date = st.sidebar.date_input(
            "Fecha de Inicio Histórico",
            value=st.session_state.start_date_val,
            help="Fecha inicial de descarga histórica para diagnósticos, optimización y backtesting."
        )
        freq_reb = st.sidebar.selectbox(
            "Rebalanceo (Meses)",
            options=opciones_freq,
            index=idx_freq,
            help="Frecuencia en meses con la que se recalibran y rebalancean los pesos en el backtest."
        )
        costo_bps = st.sidebar.slider(
            "Costos de Transacción (bps)",
            min_value=0,
            max_value=30,
            value=st.session_state.costo_bps_val,
            help="Costo estimado (comisiones + slippage) en puntos básicos aplicado sobre el turnover de cada rebalanceo."
        )

        st.sidebar.subheader("💰 Gestión Táctica")
        capital_total = st.sidebar.number_input(
            "Capital Total ($)",
            min_value=1000,
            value=st.session_state.capital_total_val,
            step=5000,
            help="Capital base en USD utilizado para asignar montos y dimensionar trades en la Mesa Táctica."
        )
        riesgo_pct = st.sidebar.slider(
            "Riesgo Máximo por Trade (%)",
            min_value=0.5,
            max_value=5.0,
            value=float(st.session_state.riesgo_pct_val),
            step=0.25,
            help="Porcentaje máximo del capital total a arriesgar por operación según el Stop-Loss por ATR."
        ) / 100.0

        if len(tickers_sel) < 3:
            st.warning("⚠️ Agrega al menos 3 activos en la barra lateral para ejecutar la optimización.")
            st.stop()

        opt_independientes = self._render_parametros_optimizaciones()
        bl_params, views_validas = self._render_bloque_black_litterman(tickers_sel)
        opt_independientes.update(bl_params)

        return {
            "tickers_sel": tickers_sel,
            "candidatos_sel": candidatos_sel,
            "start_date": start_date,
            "freq_reb": freq_reb,
            "costo_bps": costo_bps,
            "capital_total": capital_total,
            "riesgo_pct": riesgo_pct,
            "opt_independientes": opt_independientes,
            "views_validas": views_validas,
        }

    def _render_parametros_optimizaciones(self) -> dict:
        st.sidebar.subheader("🎯 Parámetros por Optimización")

        ventana_def = 0 if config.VENTANA_EST_MESES is None else int(config.VENTANA_EST_MESES)

        st.session_state.setdefault("ms_method_cov", "ledoit")
        st.session_state.setdefault("ms_permitir_cortos", False)
        st.session_state.setdefault("ms_ventana_meses", ventana_def)

        st.session_state.setdefault("mr_method_cov", "ledoit")
        st.session_state.setdefault("mr_permitir_cortos", False)
        st.session_state.setdefault("mr_ventana_meses", ventana_def)

        st.session_state.setdefault("rp_method_cov", "ledoit")
        st.session_state.setdefault("rp_ventana_meses", ventana_def)

        with st.sidebar.expander("📈 Max Sharpe", expanded=False):
            ms_method_cov = st.selectbox(
                "Estimador de covarianza",
                options=["ledoit", "hist"],
                key="ms_method_cov",
                help="'ledoit' aplica Shrinkage de Ledoit-Wolf para estabilizar la matriz de covarianza; 'hist' usa la covarianza muestral directa."
            )
            ms_permitir_cortos = st.toggle(
                "Permitir ventas en corto",
                key="ms_permitir_cortos",
                help="Si está desactivado, opera Long-Only (pesos >= 0). Si está activado, habilita posiciones cortas (hasta -100%) y largos hasta 200%."
            )
            ms_ventana_meses = st.number_input(
                "Ventana de estimación (meses, 0 = auto)",
                min_value=0,
                max_value=120,
                step=1,
                key="ms_ventana_meses",
                help="Cantidad de meses históricos usados en cada recálculo del backtest. Usa 0 para cálculo automático (T >= 2*N, mín. 12 meses)."
            )

        with st.sidebar.expander("🛡️ Min Risk (GMVP)", expanded=False):
            mr_method_cov = st.selectbox(
                "Estimador de covarianza",
                options=["ledoit", "hist"],
                key="mr_method_cov",
                help="'ledoit' aplica Shrinkage de Ledoit-Wolf para reducir ruido en la minimización de varianza; 'hist' usa covarianza muestral."
            )
            mr_permitir_cortos = st.toggle(
                "Permitir ventas en corto",
                key="mr_permitir_cortos",
                help="Permite o restringe posiciones cortas al buscar el Portafolio de Mínima Varianza Global."
            )
            mr_ventana_meses = st.number_input(
                "Ventana de estimación (meses, 0 = auto)",
                min_value=0,
                max_value=120,
                step=1,
                key="mr_ventana_meses",
                help="Meses de historia utilizados por ventana en el backtest de Min Risk. Usa 0 para ventana automática."
            )

        with st.sidebar.expander("⚖️ Risk Parity", expanded=False):
            rp_method_cov = st.selectbox(
                "Estimador de covarianza",
                options=["ledoit", "hist"],
                key="rp_method_cov",
                help="Define la matriz de covarianza ('ledoit' o 'hist') usada para equilibrar la contribución al riesgo de cada activo (siempre Long-Only)."
            )
            rp_ventana_meses = st.number_input(
                "Ventana de estimación (meses, 0 = auto)",
                min_value=0,
                max_value=120,
                step=1,
                key="rp_ventana_meses",
                help="Meses de historia por ventana en el backtest de Risk Parity. Usa 0 para ventana automática."
            )

        return {
            "ms_method_cov": ms_method_cov,
            "ms_permitir_cortos": bool(ms_permitir_cortos),
            "ms_ventana_meses": int(ms_ventana_meses),
            "mr_method_cov": mr_method_cov,
            "mr_permitir_cortos": bool(mr_permitir_cortos),
            "mr_ventana_meses": int(mr_ventana_meses),
            "rp_method_cov": rp_method_cov,
            "rp_ventana_meses": int(rp_ventana_meses),
        }

    def _render_bloque_black_litterman(self, tickers_sel: list[str]) -> tuple[dict, list[dict]]:
        ventana_def = 0 if config.VENTANA_EST_MESES is None else int(config.VENTANA_EST_MESES)
        emrp_pct_def = float(round(config.EMRP_ANUAL * 100.0, 2))

        st.session_state.setdefault("bl_method_cov", "ledoit")
        st.session_state.setdefault("bl_emrp_pct", emrp_pct_def)
        st.session_state.setdefault("bl_ventana_meses", ventana_def)

        with st.sidebar.expander("🧠 Black-Litterman", expanded=False):
            bl_method_cov = st.selectbox(
                "Estimador de covarianza",
                options=["ledoit", "hist"],
                key="bl_method_cov",
                help="Estimador de covarianza ('ledoit' o 'hist') base para los retornos implícitos de equilibrio y la optimización Black-Litterman."
            )
            bl_emrp_pct = st.number_input(
                "Prima de riesgo estructural EMRP (% anual)",
                min_value=0.0,
                max_value=25.0,
                step=0.25,
                key="bl_emrp_pct",
                help="Prima de riesgo de mercado anualizada usada para calibrar la aversión al riesgo implícita (delta) en Black-Litterman."
            )
            bl_ventana_meses = st.number_input(
                "Ventana de estimación (meses, 0 = auto)",
                min_value=0,
                max_value=120,
                step=1,
                key="bl_ventana_meses",
                help="Meses de historia por ventana en el backtest de Black-Litterman. Usa 0 para ventana automática."
            )

            st.markdown("---")
            st.markdown("**➕ Crear nuevo View**")

            tipo_view = st.radio(
                "Tipo de View:",
                ["Absoluto", "Relativo"],
                horizontal=True,
                key="bl_tipo_input",
                help="Elige 'Absoluto' para un activo o 'Relativo' para comparar el diferencial entre dos activos."
            )
            act_1 = st.selectbox(
                "Activo Principal:",
                tickers_sel,
                key="bl_act1_input",
                help="Activo sobre el que se proyecta el retorno o el rendimiento superior."
            )

            if tipo_view == "Relativo":
                opciones_act2 = [t for t in tickers_sel if t != act_1]
                act_2 = st.selectbox(
                    "Supera a (Activo 2):",
                    opciones_act2,
                    key="bl_act2_input",
                    help="Activo de referencia contra el cual se mide el spread esperado."
                )
                ret_val = st.slider(
                    "Spread Esperado Anual (%)",
                    -30.0,
                    50.0,
                    5.0,
                    step=0.5,
                    key="bl_ret_rel",
                    help="Diferencial de retorno anual esperado de Activo Principal menos Activo 2."
                )
            else:
                act_2 = "-"
                ret_val = st.slider(
                    "Retorno Esperado Anual (%)",
                    -20.0,
                    60.0,
                    15.0,
                    step=0.5,
                    key="bl_ret_abs",
                    help="Retorno anual esperado para el activo seleccionado."
                )

            if st.button("Agregar View", width="stretch", help="Añade este view a la lista activa de Black-Litterman."):
                st.session_state.bl_views.append({
                    "tipo": tipo_view,
                    "activo_1": act_1,
                    "activo_2": act_2,
                    "retorno": ret_val
                })
                st.rerun()

            st.markdown("---")
            st.markdown("**Views activos**")

            views_validas = [
                v for v in st.session_state.bl_views
                if v["activo_1"] in tickers_sel and (v["tipo"] == "Absoluto" or v["activo_2"] in tickers_sel)
            ]
            st.session_state.bl_views = views_validas

            if not views_validas:
                st.caption("Sin views activos (Black-Litterman usará solo equilibrio de mercado).")
            else:
                for idx, v in enumerate(views_validas):
                    col_txt, col_del = st.columns([0.82, 0.18])
                    if v["tipo"] == "Absoluto":
                        col_txt.markdown(f"• **{v['activo_1']}**: `{v['retorno']:+.1f}%`")
                    else:
                        col_txt.markdown(f"• **{v['activo_1']} - {v['activo_2']}**: `{v['retorno']:+.1f}%`")
                    if col_del.button("✕", key=f"del_view_{idx}", help="Eliminar este view de Black-Litterman"):
                        st.session_state.bl_views.pop(idx)
                        st.rerun()

        bl_params = {
            "bl_method_cov": bl_method_cov,
            "bl_emrp_pct": float(bl_emrp_pct),
            "bl_ventana_meses": int(bl_ventana_meses),
        }
        return bl_params, views_validas

    def render_acciones_finales(self, params: dict, views_activas_finales: list[dict]):
        st.sidebar.markdown("---")
        st.sidebar.button(
            "Guardar Configuración",
            width='stretch',
            on_click=self.sm.activar_popup_guardar,
            help="Guarda todos los parámetros y ajustes de cada optimización en memoria (CSV)."
        )

        if st.session_state.get("guardar_config_ahora", False):
            try:
                self.sm.guardar_memoria_csv(params, views_activas_finales)
                st.session_state["notif_guardado_ok"] = True
            finally:
                st.session_state["guardar_config_ahora"] = False
                self.sm.limpiar_overlay()

        if st.session_state.pop("notif_guardado_ok", False):
            st.sidebar.success("✅ Parámetros guardados en memoria.")

        st.sidebar.button(
            "Generar Reporte PDF Completo",
            width='stretch',
            on_click=self.sm.activar_popup_pdf,
            help="Genera un reporte PDF ejecutivo con las tablas, gráficos y tableros tácticos actuales."
        )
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
                width='stretch',
            )