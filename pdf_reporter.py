import os
import io
import tempfile
from datetime import datetime
import pandas as pd
from fpdf import FPDF


def _limpiar_texto(texto: str) -> str:
    """Elimina emojis o caracteres fuera de Latin-1 para compatibilidad nativa con FPDF."""
    return str(texto).encode("latin-1", "ignore").decode("latin-1").strip()


class QuantReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(90, 90, 90)
        self.cell(0, 8, "Plataforma Cuantitativa de Optimizacion & Backtesting | Reporte Ejecutivo", border="B", align="L")
        self.ln(12)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 10, f"Generado el {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Pagina {self.page_no()}", align="C")

    def titulo_seccion(self, titulo: str):
        self.ln(4)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(20, 55, 95)
        self.cell(0, 9, _limpiar_texto(titulo), ln=True)
        self.set_draw_color(20, 55, 95)
        self.line(self.get_x(), self.get_y(), 200, self.get_y())
        self.ln(4)

    def subtitulo(self, texto: str):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(50, 50, 50)
        self.cell(0, 7, _limpiar_texto(texto), ln=True)
        self.ln(1)

    def agregar_tabla_df(self, df: pd.DataFrame, max_cols: int = 10):
        if df is None or df.empty:
            return
        df_show = df.copy()
        if df_show.index.name or not isinstance(df_show.index, pd.RangeIndex):
            df_show = df_show.reset_index()
        df_show = df_show.iloc[:, :max_cols]

        cols = [str(c) for c in df_show.columns]
        ancho_total = 190.0
        ancho_col = ancho_total / len(cols)

        # Encabezados
        self.set_font("Helvetica", "B", 7.5)
        self.set_fill_color(30, 65, 105)
        self.set_text_color(255, 255, 255)
        for col in cols:
            self.cell(ancho_col, 6.5, _limpiar_texto(col)[:18], border=1, align="C", fill=True)
        self.ln()

        # Filas
        self.set_font("Helvetica", "", 7.2)
        self.set_text_color(30, 30, 30)
        for idx, (_, row) in enumerate(df_show.iterrows()):
            if self.get_y() > 265:
                self.add_page()
            fill = idx % 2 == 1
            self.set_fill_color(242, 245, 249)
            for val in row:
                if isinstance(val, float):
                    txt = f"{val:.3f}"
                else:
                    txt = str(val)
                self.cell(ancho_col, 6, _limpiar_texto(txt)[:18], border=1, align="C", fill=fill)
            self.ln()
        self.ln(4)

    def agregar_imagen_bytes(self, img_bytes: bytes, caption: str = "", ancho_mm: float = 185.0):
        if not img_bytes:
            return
        if self.get_y() > 175:
            self.add_page()
        if caption:
            self.subtitulo(caption)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(img_bytes)
            tmp_path = tmp.name
        try:
            self.image(tmp_path, x=12, w=ancho_mm)
            self.ln(4)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def agregar_imagen_ruta(self, ruta: str, caption: str = "", ancho_mm: float = 185.0):
        if ruta and os.path.exists(ruta):
            with open(ruta, "rb") as f:
                self.agregar_imagen_bytes(f.read(), caption=caption, ancho_mm=ancho_mm)


def construir_reporte_pdf(
    parametros: dict,
    views_bl: list[dict],
    figuras_plotly: list[tuple[str, object]],
    imagenes_png: list[tuple[str, str]],
    tablas: list[tuple[str, pd.DataFrame]]
) -> bytes:
    """
    Compila el estado actual completo de la UI en un documento PDF en memoria (bytes).
    """
    pdf = QuantReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # 1. Portada / Resumen de Parámetros Activos
    pdf.titulo_seccion("1. Configuracion Actual del Modelo")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(40, 40, 40)
    for k, v in parametros.items():
        pdf.cell(0, 6, _limpiar_texto(f"- {k}: {v}"), ln=True)

    pdf.ln(2)
    pdf.subtitulo("Views Black-Litterman Activos:")
    pdf.set_font("Helvetica", "", 9)
    if not views_bl:
        pdf.cell(0, 6, "- Sin views activos (Equilibrio de mercado puro).", ln=True)
    else:
        for v in views_bl:
            if v["tipo"] == "Absoluto":
                desc = f"- Absoluto: {v['activo_1']} -> Retorno esperado {v['retorno']:+.1f}%"
            else:
                desc = f"- Relativo: {v['activo_1']} sobre {v['activo_2']} -> Spread {v['retorno']:+.1f}%"
            pdf.cell(0, 6, _limpiar_texto(desc), ln=True)

    # 2. Tablas Cuantitativas y Métricas
    pdf.add_page()
    pdf.titulo_seccion("2. Tablas de Asignacion, Riesgo, Backtesting y Ejecucion Tactica")
    for titulo_tabla, df in tablas:
        if df is not None and not df.empty:
            pdf.subtitulo(titulo_tabla)
            pdf.agregar_tabla_df(df)

    # 3. Gráficas Interactivas Capturadas de la UI (Plotly -> PNG)
    pdf.add_page()
    pdf.titulo_seccion("3. Graficas Analiticas de la Sesion")
    for titulo_fig, fig in figuras_plotly:
        if fig is not None:
            try:
                img_bytes = fig.to_image(format="png", width=1100, height=520, scale=2)
                pdf.agregar_imagen_bytes(img_bytes, caption=titulo_fig)
            except Exception:
                pass

    # 4. Gráficas Diagnósticas y Tablero Táctico (.PNG)
    rutas_validas = [(t, r) for t, r in imagenes_png if r and os.path.exists(r)]
    if rutas_validas:
        pdf.add_page()
        pdf.titulo_seccion("4. Diagnosticos Estadisticos y Tablero Tactico")
        for titulo_png, ruta_png in rutas_validas:
            pdf.agregar_imagen_ruta(ruta_png, caption=titulo_png)

    return bytes(pdf.output())