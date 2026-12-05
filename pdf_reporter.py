import copy
import io
import os
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
from fpdf import FPDF
from PIL import Image


_REEMPLAZOS_UNICODE = (
    ("—", "-"),
    ("–", "-"),
    ("→", "->"),
    ("•", "-"),
    ("Δ", "Delta "),
    ("α", "alpha"),
    ("β", "beta"),
    ("≥", ">="),
    ("≤", "<="),
    ("✅", "[OK]"),
    ("❌", "[NO]"),
    ("⚠️", "[!]"),
    ("⚠", "[!]"),
)


def _limpiar_texto(texto: str) -> str:
    """Normaliza símbolos Unicode comunes y elimina caracteres fuera de Latin-1 para FPDF."""
    s = str(texto)
    for origen, destino in _REEMPLAZOS_UNICODE:
        s = s.replace(origen, destino)
    return s.encode("latin-1", "ignore").decode("latin-1").strip()


def _normalizar_imagen_con_tamano(img_bytes: bytes) -> tuple[io.BytesIO, tuple[int, int]]:
    """Convierte PNG/RGBA a JPEG RGB en memoria y devuelve el buffer junto a (ancho_px, alto_px)."""
    img = Image.open(io.BytesIO(img_bytes))
    if img.mode in ("RGBA", "LA", "P"):
        fondo = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "P":
            img = img.convert("RGBA")
        fondo.paste(img, mask=img.split()[-1])
        img = fondo
    elif img.mode != "RGB":
        img = img.convert("RGB")
    tamano = img.size
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88, optimize=False)
    buf.seek(0)
    return buf, tamano


def _normalizar_imagen_rapida(img_bytes: bytes) -> io.BytesIO:
    """Convierte PNG/RGBA a JPEG RGB en memoria para evitar la descompresión lenta de canal alfa en FPDF."""
    buf, _ = _normalizar_imagen_con_tamano(img_bytes)
    return buf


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
        self.cell(0, 9, _limpiar_texto(titulo), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(20, 55, 95)
        self.line(self.get_x(), self.get_y(), 200, self.get_y())
        self.ln(4)

    def subtitulo(self, texto: str):
        if self.get_y() > 265:
            self.add_page()
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(50, 50, 50)
        self.cell(0, 7, _limpiar_texto(texto), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def _dividir_lineas(self, ancho: float, line_h: float, texto: str) -> list[str]:
        """Calcula las líneas envueltas de una celda con compatibilidad entre versiones de fpdf2."""
        try:
            lineas = self.multi_cell(ancho, line_h, texto, dry_run=True, output="LINES")
        except TypeError:
            lineas = self.multi_cell(ancho, line_h, texto, split_only=True)
        return lineas if lineas else [""]

    def agregar_tabla_df(self, df: pd.DataFrame, max_cols: int = 12):
        """Renderiza DataFrames con ajuste de texto multilínea y alturas dinámicas para evitar desbordes."""
        if df is None or df.empty:
            return
        df_show = df.copy()
        if df_show.index.name or not isinstance(df_show.index, pd.RangeIndex):
            df_show = df_show.reset_index()
        df_show = df_show.iloc[:, :max_cols]

        cols = [str(c).replace("_", " ") for c in df_show.columns]
        num_cols = len(cols)
        ancho_total = 190.0

        pesos_ancho = []
        for idx_c, col_name in enumerate(df_show.columns):
            max_cell_len = (
                max((len(str(x)) for x in df_show.iloc[:, idx_c].fillna("-")), default=5)
                if len(df_show) > 0
                else 5
            )
            max_len_col = max(len(str(col_name)), max_cell_len)
            pesos_ancho.append(max(min(max_len_col, 24), 7))
        suma_pesos = sum(pesos_ancho)
        anchos = [ancho_total * (p / suma_pesos) for p in pesos_ancho]

        font_size = 6.2 if num_cols >= 8 else 7.2
        line_h = 3.8 if num_cols >= 8 else 4.5

        def dibujar_encabezado():
            self.set_font("Helvetica", "B", font_size)
            self.set_fill_color(30, 65, 105)
            self.set_text_color(255, 255, 255)
            x_ini = 10.0
            max_lineas = 1
            textos_limpios = [_limpiar_texto(c) for c in cols]
            for i, txt in enumerate(textos_limpios):
                lineas = self._dividir_lineas(anchos[i], line_h, txt)
                max_lineas = max(max_lineas, len(lineas))
            altura_fila = max_lineas * line_h + 2.0

            if self.get_y() + altura_fila > 272:
                self.add_page()
                self.set_font("Helvetica", "B", font_size)
                self.set_fill_color(30, 65, 105)
                self.set_text_color(255, 255, 255)

            y_ini = self.get_y()
            x_curr = x_ini
            for i, txt in enumerate(textos_limpios):
                self.rect(x_curr, y_ini, anchos[i], altura_fila, style="FD")
                self.set_xy(x_curr, y_ini + 1.0)
                self.multi_cell(anchos[i], line_h, txt, border=0, align="C")
                x_curr += anchos[i]
            self.set_xy(x_ini, y_ini + altura_fila)

        dibujar_encabezado()

        for idx, (_, row) in enumerate(df_show.iterrows()):
            self.set_font("Helvetica", "", font_size)
            self.set_text_color(30, 30, 30)
            celdas_txt = []
            max_lineas = 1
            for i, val in enumerate(row):
                if pd.isna(val):
                    txt = "-"
                elif isinstance(val, (float, np.floating)):
                    txt = f"{float(val):.3f}"
                else:
                    txt = _limpiar_texto(str(val))
                celdas_txt.append(txt)
                lineas = self._dividir_lineas(anchos[i], line_h, txt)
                max_lineas = max(max_lineas, len(lineas))
            altura_fila = max_lineas * line_h + 1.8

            if self.get_y() + altura_fila > 272:
                self.add_page()
                dibujar_encabezado()
                self.set_font("Helvetica", "", font_size)
                self.set_text_color(30, 30, 30)

            y_ini = self.get_y()
            x_curr = 10.0
            if idx % 2 == 1:
                self.set_fill_color(242, 245, 249)
            else:
                self.set_fill_color(255, 255, 255)

            for i, txt in enumerate(celdas_txt):
                self.rect(x_curr, y_ini, anchos[i], altura_fila, style="FD")
                self.set_xy(x_curr, y_ini + 0.9)
                self.multi_cell(anchos[i], line_h, txt, border=0, align="C")
                x_curr += anchos[i]
            self.set_xy(10.0, y_ini + altura_fila)
        self.ln(4)

    def agregar_imagen_bytes(self, img_bytes: bytes, caption: str = "", ancho_mm: float = 185.0):
        if not img_bytes:
            return
        buf_img, (w_px, h_px) = _normalizar_imagen_con_tamano(img_bytes)
        aspecto = (h_px / w_px) if w_px > 0 else 0.55
        alto_max_pagina = 235.0
        ancho_final = ancho_mm
        alto_mm = ancho_final * aspecto
        if alto_mm > alto_max_pagina:
            alto_mm = alto_max_pagina
            ancho_final = alto_mm / aspecto if aspecto > 0 else ancho_mm

        espacio_caption = 9.0 if caption else 0.0
        if self.get_y() + espacio_caption + alto_mm > 275.0:
            self.add_page()
        if caption:
            self.subtitulo(caption)
        x_izq = 10.0 + max(0.0, (190.0 - ancho_final) / 2.0)
        self.image(buf_img, x=x_izq, w=ancho_final)
        self.ln(4)

    def agregar_imagen_ruta(self, ruta: str, caption: str = "", ancho_mm: float = 185.0):
        if ruta and os.path.exists(ruta):
            with open(ruta, "rb") as f:
                self.agregar_imagen_bytes(f.read(), caption=caption, ancho_mm=ancho_mm)

    def agregar_grid_imagenes(self, items: list[tuple[str, bytes]], cols: int = 2):
        """Renderiza imágenes en cuadrícula de 2 columnas directamente desde memoria respetando proporciones."""
        if not items:
            return
        cols = max(1, int(cols))
        espacio_x = 6.0
        ancho_col = (190.0 - espacio_x * (cols - 1)) / cols

        for i in range(0, len(items), cols):
            par = items[i:i + cols]
            preparados = []
            alto_fila = 0.0
            for titulo, img_bytes in par:
                if not img_bytes:
                    preparados.append((titulo, None, 0.0))
                    continue
                buf_img, (w_px, h_px) = _normalizar_imagen_con_tamano(img_bytes)
                alto_img = ancho_col * (h_px / w_px) if w_px > 0 else 56.0
                alto_fila = max(alto_fila, alto_img)
                preparados.append((titulo, buf_img, alto_img))

            if alto_fila <= 0:
                continue

            if self.get_y() + alto_fila + 12.0 > 274.0:
                self.add_page()
            y_fila = self.get_y()

            for j, (titulo, buf_img, _) in enumerate(preparados):
                if buf_img is None:
                    continue
                x_pos = 10.0 + j * (ancho_col + espacio_x)
                self.set_xy(x_pos, y_fila)
                self.set_font("Helvetica", "B", 8.5)
                self.set_text_color(45, 45, 45)
                self.cell(ancho_col, 5, _limpiar_texto(titulo), align="C")
                self.image(buf_img, x=x_pos, y=y_fila + 5.5, w=ancho_col)

            self.set_y(y_fila + alto_fila + 10.0)


def _exportar_plotly_a_color(fig, width: int = 950, height: int = 450, scale: int = 1) -> bytes:
    """Fuerza paleta de colores explícita antes de exportar con Kaleido para evitar trazos en negro."""
    fig_color = copy.deepcopy(fig)
    paleta = px.colors.qualitative.Plotly + px.colors.qualitative.D3
    fig_color.update_layout(
        template="plotly_white",
        colorway=paleta,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#222222")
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
                if getattr(trace.line, "color", None) is None:
                    trace.line.color = color_idx
                if getattr(trace.marker, "color", None) is None:
                    if hasattr(trace, "x") and trace.x is not None and len(trace.x) > 1 and trace.mode == "markers+text":
                        trace.marker.color = [paleta[k % len(paleta)] for k in range(len(trace.x))]
                    else:
                        trace.marker.color = color_idx
        elif trace.type == "bar":
            if getattr(trace.marker, "color", None) is None:
                trace.marker.color = color_idx
    return fig_color.to_image(format="png", width=width, height=height, scale=scale)


def construir_reporte_pdf(
    parametros: dict,
    views_bl: list[dict],
    figuras_plotly: list[tuple[str, object]] = None,
    imagenes_png: list[tuple[str, str]] = None,
    tablas: list[tuple[str, pd.DataFrame]] = None,
    distribuciones_grid: list[tuple[str, bytes]] = None,
    donas_grid: list[tuple[str, bytes]] = None,
    tableros_tacticos_4: dict = None,
    figuras_bytes: list[tuple[str, bytes]] = None,
    imagenes_png_bytes: list[tuple[str, bytes]] = None,
) -> bytes:
    """Compila el estado actual completo de la UI en un documento PDF en memoria (bytes)."""
    pdf = QuantReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # 1. Portada / Resumen de Parámetros Activos
    pdf.titulo_seccion("1. Configuracion Actual del Modelo")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(40, 40, 40)
    for k, v in parametros.items():
        pdf.cell(0, 6, _limpiar_texto(f"- {k}: {v}"), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(2)
    pdf.subtitulo("Views Black-Litterman Activos:")
    pdf.set_font("Helvetica", "", 9)
    if not views_bl:
        pdf.cell(0, 6, "- Sin views activos (Equilibrio de mercado puro).", new_x="LMARGIN", new_y="NEXT")
    else:
        for v in views_bl:
            if v["tipo"] == "Absoluto":
                desc = f"- Absoluto: {v['activo_1']} -> Retorno esperado {v['retorno']:+.1f}%"
            else:
                desc = f"- Relativo: {v['activo_1']} sobre {v['activo_2']} -> Spread {v['retorno']:+.1f}%"
            pdf.cell(0, 6, _limpiar_texto(desc), new_x="LMARGIN", new_y="NEXT")

    # 2. Tablas Cuantitativas y Métricas
    if tablas:
        pdf.add_page()
        pdf.titulo_seccion("2. Tablas de Asignacion, Riesgo, Backtesting y Ejecucion Tactica")
        for titulo_tabla, df in tablas:
            if df is not None and not df.empty:
                pdf.subtitulo(titulo_tabla)
                pdf.agregar_tabla_df(df)

    # 3. Gráficas Interactivas (Donas 2 por fila + Series y Barras)
    if donas_grid or figuras_bytes or figuras_plotly:
        pdf.add_page()
        pdf.titulo_seccion("3. Asignacion de Capital y Series de Desempeno")
        if donas_grid:
            pdf.agregar_grid_imagenes(donas_grid, cols=2)
        if figuras_bytes:
            for titulo_fig, img_bytes in figuras_bytes:
                pdf.agregar_imagen_bytes(img_bytes, caption=titulo_fig)
        if figuras_plotly:
            for titulo_fig, fig in figuras_plotly:
                if fig is not None:
                    img_bytes = _exportar_plotly_a_color(fig)
                    pdf.agregar_imagen_bytes(img_bytes, caption=titulo_fig)

    # 4. Distribuciones Mensuales por Activo
    if distribuciones_grid:
        pdf.add_page()
        pdf.titulo_seccion("4. Distribucion de Retornos Mensuales por Activo")
        pdf.agregar_grid_imagenes(distribuciones_grid, cols=2)

    # 5. Diagnósticos Estadísticos y Mapas PNG
    if imagenes_png_bytes or imagenes_png:
        pdf.add_page()
        pdf.titulo_seccion("5. Diagnosticos Estadisticos y Matrices Estructurales")
        if imagenes_png_bytes:
            for titulo_png, img_bytes in imagenes_png_bytes:
                pdf.agregar_imagen_bytes(img_bytes, caption=titulo_png)
        if imagenes_png:
            for titulo_png, ruta_png in imagenes_png:
                pdf.agregar_imagen_ruta(ruta_png, caption=titulo_png)

    # 6. Mesa Táctica y Tableros de Ejecución por Modelo
    if tableros_tacticos_4:
        pdf.add_page()
        pdf.titulo_seccion("6. Mesa Tactica y Tableros de Ejecucion por Modelo")
        for mod_nombre, datos_mod in tableros_tacticos_4.items():
            pdf.subtitulo(f"Modelo Base: {mod_nombre}")
            c_ind = datos_mod.get("cuadro_indicadores")
            c_est = datos_mod.get("cuadro_estrategias")
            b_tab = datos_mod.get("imagen_bytes")
            r_tab = datos_mod.get("ruta_tablero")
            if c_ind is not None and not c_ind.empty:
                pdf.agregar_tabla_df(c_ind)
            if c_est is not None and not c_est.empty:
                pdf.agregar_tabla_df(c_est)
            if b_tab:
                pdf.agregar_imagen_bytes(b_tab, caption=f"Tablero de Decision - {mod_nombre}")
            elif r_tab:
                pdf.agregar_imagen_ruta(r_tab, caption=f"Tablero de Decision - {mod_nombre}")

    salida = pdf.output()
    return bytes(salida) if isinstance(salida, (bytes, bytearray)) else salida.encode("latin-1")