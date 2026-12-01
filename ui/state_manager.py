import os
import json
from datetime import datetime
import pandas as pd
import streamlit as st
import config


class StateManager:
    """Gestiona los overlays bloqueantes instantáneos y la persistencia en CSV."""

    def __init__(self):
        self.ruta_csv = os.path.join(config.OUTPUT_DIR, "ui_parametros_guardados.csv")
        self.modal_placeholder = st.empty()
        self.html_pdf = self._generar_html_popup(
            "Reporte generándose...",
            "Por favor espere. Capturando gráficas a color, estadística completa y tableros tácticos."
        )
        self.html_guardar = self._generar_html_popup(
            "Guardando configuración en memoria...",
            "Por favor espere. Actualizando todos los parámetros activos del modelo en memoria."
        )

    @staticmethod
    def _generar_html_popup(titulo: str, subtitulo: str) -> str:
        return f"""
        <style>
        .pdf-overlay-backdrop {{
            position: fixed;
            top: 0; left: 0; width: 100vw; height: 100vh;
            background-color: rgba(15, 23, 42, 0.72);
            backdrop-filter: blur(4px);
            z-index: 999999;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .pdf-overlay-card {{
            background: #ffffff;
            color: #1e293b;
            padding: 32px 40px;
            border-radius: 14px;
            box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35);
            text-align: center;
            max-width: 440px;
            width: 90%;
            border-top: 6px solid #14375f;
        }}
        .pdf-spinner {{
            margin: 0 auto 18px auto;
            width: 46px;
            height: 46px;
            border: 5px solid #e2e8f0;
            border-top: 5px solid #14375f;
            border-radius: 50%;
            animation: spinPdf 0.9s linear infinite;
        }}
        @keyframes spinPdf {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
        </style>
        <div class="pdf-overlay-backdrop">
            <div class="pdf-overlay-card">
                <div class="pdf-spinner"></div>
                <h3 style="margin: 0 0 10px 0; font-size: 20px; color: #14375f;">{titulo}</h3>
                <p style="margin: 0; font-size: 14px; color: #475569; line-height: 1.5;">
                    {subtitulo}<br>
                </p>
            </div>
        </div>
        """

    def activar_popup_pdf(self):
        st.session_state["generar_pdf_ahora"] = True
        self.modal_placeholder.markdown(self.html_pdf, unsafe_allow_html=True)

    def activar_popup_guardar(self):
        st.session_state["guardar_config_ahora"] = True
        self.modal_placeholder.markdown(self.html_guardar, unsafe_allow_html=True)

    def renderizar_overlay_activo(self):
        if st.session_state.get("generar_pdf_ahora", False):
            self.modal_placeholder.markdown(self.html_pdf, unsafe_allow_html=True)
        elif st.session_state.get("guardar_config_ahora", False):
            self.modal_placeholder.markdown(self.html_guardar, unsafe_allow_html=True)

    def limpiar_overlay(self):
        self.modal_placeholder.empty()

    def inicializar_memoria(self):
        if "memoria_cargada" not in st.session_state:
            mem = self.cargar_memoria_csv()
            st.session_state.lista_tickers = mem["lista_tickers"]
            st.session_state.lista_candidatos = mem["lista_candidatos"]
            st.session_state.start_date_val = mem["start_date"]
            st.session_state.freq_reb_val = mem["freq_reb"]
            st.session_state.costo_bps_val = mem["costo_bps"]
            st.session_state.capital_total_val = mem["capital_total"]
            st.session_state.riesgo_pct_val = mem["riesgo_pct_ui"]
            st.session_state.bl_views = mem["bl_views"]
            st.session_state.memoria_cargada = True

    def cargar_memoria_csv(self) -> dict:
        defaults = {
            "lista_tickers": list(config.TICKERS),
            "lista_candidatos": [t for t in ['GLD', 'XLP', 'XLU', 'TLT'] if t not in config.TICKERS],
            "start_date": pd.to_datetime(config.START_DATE).date(),
            "freq_reb": 3,
            "costo_bps": int(config.COSTO_BPS),
            "capital_total": 100000,
            "riesgo_pct_ui": 1.0,
            "bl_views": [
                {"tipo": "Absoluto", "activo_1": "NVDA", "activo_2": "-", "retorno": 18.0},
                {"tipo": "Absoluto", "activo_1": "MSFT", "activo_2": "-", "retorno": 14.0},
                {"tipo": "Relativo", "activo_1": "AMD", "activo_2": "QCOM", "retorno": 5.0},
            ],
        }
        if not os.path.exists(self.ruta_csv):
            return defaults

        try:
            df_mem = pd.read_csv(self.ruta_csv, index_col="Parametro")
            datos = df_mem["Valor"].to_dict()
            tickers_csv = [t.strip() for t in str(datos.get("tickers", "")).split(";") if t.strip()]
            cands_csv = [t.strip() for t in str(datos.get("candidatos_externos", "")).split(";") if t.strip()]
            views_raw = str(datos.get("bl_views_json", "[]"))

            return {
                "lista_tickers": tickers_csv if len(tickers_csv) >= 3 else defaults["lista_tickers"],
                "lista_candidatos": cands_csv,
                "start_date": pd.to_datetime(datos.get("start_date", config.START_DATE)).date(),
                "freq_reb": int(float(datos.get("freq_reb_meses", defaults["freq_reb"]))),
                "costo_bps": int(float(datos.get("costo_bps", defaults["costo_bps"]))),
                "capital_total": int(float(datos.get("capital_total", defaults["capital_total"]))),
                "riesgo_pct_ui": float(datos.get("riesgo_pct", defaults["riesgo_pct_ui"])),
                "bl_views": json.loads(views_raw) if views_raw else [],
            }
        except Exception:
            return defaults

    def guardar_memoria_csv(self, params: dict, views_bl: list[dict]):
        os.makedirs(os.path.dirname(self.ruta_csv), exist_ok=True)
        riesgo_pct_100 = round(float(params["riesgo_pct"]) * 100.0, 4)
        registros = [
            {"Parametro": "ultima_actualizacion", "Valor": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
            {"Parametro": "tickers", "Valor": ";".join(params["tickers_sel"])},
            {"Parametro": "candidatos_externos", "Valor": ";".join(params["candidatos_sel"])},
            {"Parametro": "start_date", "Valor": str(params["start_date"])},
            {"Parametro": "freq_reb_meses", "Valor": int(params["freq_reb"])},
            {"Parametro": "costo_bps", "Valor": int(params["costo_bps"])},
            {"Parametro": "capital_total", "Valor": int(params["capital_total"])},
            {"Parametro": "riesgo_pct", "Valor": riesgo_pct_100},
            {"Parametro": "bl_views_json", "Valor": json.dumps(views_bl, ensure_ascii=False)},
        ]
        pd.DataFrame(registros).to_csv(self.ruta_csv, index=False, encoding="utf-8")

        st.session_state.start_date_val = params["start_date"]
        st.session_state.freq_reb_val = params["freq_reb"]
        st.session_state.costo_bps_val = params["costo_bps"]
        st.session_state.capital_total_val = params["capital_total"]
        st.session_state.riesgo_pct_val = riesgo_pct_100