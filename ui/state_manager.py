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

    @staticmethod
    def _defaults_opt_independientes() -> dict:
        ventana_def = 0 if config.VENTANA_EST_MESES is None else int(config.VENTANA_EST_MESES)
        emrp_pct_def = float(round(config.EMRP_ANUAL * 100.0, 2))
        return {
            # Max Sharpe
            "ms_method_cov": "ledoit",
            "ms_permitir_cortos": False,
            "ms_ventana_meses": ventana_def,
            # Min Risk
            "mr_method_cov": "ledoit",
            "mr_permitir_cortos": False,
            "mr_ventana_meses": ventana_def,
            # Risk Parity
            "rp_method_cov": "ledoit",
            "rp_ventana_meses": ventana_def,
            # Black-Litterman
            "bl_method_cov": "ledoit",
            "bl_emrp_pct": emrp_pct_def,
            "bl_ventana_meses": ventana_def,
        }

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

            for k, v in mem["opt_independientes"].items():
                st.session_state[k] = v

            st.session_state.memoria_cargada = True

    def cargar_memoria_csv(self) -> dict:
        opt_def = self._defaults_opt_independientes()
        defaults = {
            "lista_tickers": list(config.TICKERS),
            "lista_candidatos": [t for t in config.CANDIDATOS_EXTERNOS if t not in config.TICKERS],
            "start_date": pd.to_datetime(config.START_DATE).date(),
            "freq_reb": int(config.FREQ_REBALANCEO),
            "costo_bps": int(config.COSTO_BPS),
            "capital_total": 100000,
            "riesgo_pct_ui": 1.0,
            "bl_views": [
                {"tipo": "Absoluto", "activo_1": "NVDA", "activo_2": "-", "retorno": 18.0},
                {"tipo": "Absoluto", "activo_1": "MSFT", "activo_2": "-", "retorno": 14.0},
                {"tipo": "Relativo", "activo_1": "AMD", "activo_2": "QCOM", "retorno": 5.0},
            ],
            "opt_independientes": opt_def,
        }
        if not os.path.exists(self.ruta_csv):
            return defaults

        try:
            df_mem = pd.read_csv(self.ruta_csv, index_col="Parametro", keep_default_na=False)
            datos = df_mem["Valor"].to_dict()
            tickers_raw = str(datos.get("tickers", "")).strip()
            cands_raw = str(datos.get("candidatos_externos", "")).strip()
            tickers_csv = [t.strip() for t in tickers_raw.split(";") if t.strip() and t.strip().lower() != "nan"]
            cands_csv = [t.strip() for t in cands_raw.split(";") if t.strip() and t.strip().lower() != "nan"]

            views_raw = str(datos.get("bl_views_json", "")).strip()
            views_loaded = []
            if views_raw and views_raw.lower() != "nan":
                parsed_views = json.loads(views_raw)
                if isinstance(parsed_views, list):
                    views_loaded = [v for v in parsed_views if isinstance(v, dict)]

            opt_csv_raw = str(datos.get("opt_independientes_json", "")).strip()
            if opt_csv_raw and opt_csv_raw.lower() != "nan":
                parsed_opt = json.loads(opt_csv_raw)
                opt_loaded = {**opt_def, **(parsed_opt if isinstance(parsed_opt, dict) else {})}
            else:
                opt_loaded = dict(opt_def)

            for m_key in ("ms_method_cov", "mr_method_cov", "rp_method_cov", "bl_method_cov"):
                opt_loaded[m_key] = opt_loaded[m_key] if opt_loaded[m_key] in ("ledoit", "hist") else "ledoit"

            def _to_bool(val) -> bool:
                if isinstance(val, str):
                    return val.strip().lower() in ("true", "1", "yes", "si", "sí")
                return bool(val)

            opt_loaded["ms_permitir_cortos"] = _to_bool(opt_loaded["ms_permitir_cortos"])
            opt_loaded["mr_permitir_cortos"] = _to_bool(opt_loaded["mr_permitir_cortos"])

            for v_key in ("ms_ventana_meses", "mr_ventana_meses", "rp_ventana_meses", "bl_ventana_meses"):
                val_v = int(float(opt_loaded.get(v_key, 0)))
                opt_loaded[v_key] = max(0, min(120, val_v))

            opt_loaded["bl_emrp_pct"] = max(
                0.0, min(25.0, float(opt_loaded.get("bl_emrp_pct", opt_def["bl_emrp_pct"])))
            )

            freq_val = int(float(datos.get("freq_reb_meses") or defaults["freq_reb"]))
            if freq_val not in (1, 3, 6, 12):
                freq_val = defaults["freq_reb"]

            costo_val = max(0, min(30, int(float(datos.get("costo_bps") or defaults["costo_bps"]))))
            capital_val = max(1000, int(float(datos.get("capital_total") or defaults["capital_total"])))
            riesgo_val = max(0.5, min(5.0, float(datos.get("riesgo_pct") or defaults["riesgo_pct_ui"])))
            start_raw = str(datos.get("start_date", "")).strip() or config.START_DATE

            return {
                "lista_tickers": tickers_csv if len(tickers_csv) >= 3 else defaults["lista_tickers"],
                "lista_candidatos": cands_csv,
                "start_date": pd.to_datetime(start_raw).date(),
                "freq_reb": freq_val,
                "costo_bps": costo_val,
                "capital_total": capital_val,
                "riesgo_pct_ui": riesgo_val,
                "bl_views": views_loaded,
                "opt_independientes": opt_loaded,
            }
        except Exception:
            return defaults

    def guardar_memoria_csv(self, params: dict, views_bl: list[dict]):
        os.makedirs(os.path.dirname(self.ruta_csv), exist_ok=True)
        riesgo_pct_100 = round(float(params["riesgo_pct"]) * 100.0, 4)
        opt_ind = params.get("opt_independientes", self._defaults_opt_independientes())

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
            {"Parametro": "opt_independientes_json", "Valor": json.dumps(opt_ind, ensure_ascii=False)},
        ]
        pd.DataFrame(registros).to_csv(self.ruta_csv, index=False, encoding="utf-8")

        st.session_state.start_date_val = params["start_date"]
        st.session_state.freq_reb_val = params["freq_reb"]
        st.session_state.costo_bps_val = params["costo_bps"]
        st.session_state.capital_total_val = params["capital_total"]
        st.session_state.riesgo_pct_val = riesgo_pct_100

        for k, v in opt_ind.items():
            if k in st.session_state and st.session_state[k] == v:
                continue
            try:
                st.session_state[k] = v
            except Exception:
                st.session_state[f"_mem_{k}"] = v