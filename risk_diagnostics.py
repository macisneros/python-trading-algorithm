"""
Módulo de Diagnóstico Estadístico, Estructural y Fundamental (risk_diagnostics.py)
--------------------------------------------------------------------------------
Implementa las herramientas de análisis exploratorio y validación teórica del
universo de activos (basadas en Luehrman y Benninga Cap. 8):
- Regímenes de volatilidad móvil (rolling volatility).
- Correlaciones lineales y clustering jerárquico (Ward).
- Condicionamiento numérico de matrices de covarianza (Condition Number).
- Descomposición de riesgo sistemático vs. idiosincrático (CAPM Beta y R²).
- Incertidumbre de estimación (Error Estándar) y no-normalidad (Skew, Curtosis).
- Evaluación de activos externos mediante la Portfolio Improvement Rule (PIR).
- Diagnóstico fundamental de solvencia crediticia (Altman Z-Score).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import riskfolio as rp
import yfinance as yf
from scipy import stats
import plotly.express as px


class RiskDiagnostics:
    """
    Clase encargada del análisis estadístico, estructural y diagnóstico teórico
    del universo de activos (Luehrman & Benninga Cap. 8).
    """

    def __init__(self, y_diario: pd.DataFrame, y_mensual: pd.DataFrame, output_dir: str = 'outputs'):
        """
        Inicializa el motor de diagnósticos con las series de retornos y carpeta de salida.

        Args:
            y_diario (pd.DataFrame): Retornos diarios de los activos del universo.
            y_mensual (pd.DataFrame): Retornos mensuales de los activos del universo.
            output_dir (str, optional): Ruta del directorio para exportar reportes Excel
                y gráficas PNG/HTML. Por defecto es 'outputs'.
        """
        self.y_diario = y_diario
        self.y_mensual = y_mensual
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def analizar_volatilidad_movil(self, ticker: str = None, ventana: int = 22) -> None:
        """
        Grafica la volatilidad móvil anualizada frente a la volatilidad incondicional
        promedio para detectar agrupamiento de volatilidad (volatility clustering).

        Args:
            ticker (str, optional): Símbolo específico a graficar. Si es None, genera
                un gráfico individual para cada activo en `outputs/volatilidad/`.
            ventana (int, optional): Ventana móvil en días bursátiles (22 ≈ 1 mes).
        """
        carpeta_vol = os.path.join(self.output_dir, 'volatilidad')
        os.makedirs(carpeta_vol, exist_ok=True)

        # Seleccionar un activo puntual o todo el universo si no se especifica ticker
        tickers_a_graficar = [ticker] if (ticker and ticker in self.y_diario.columns) else self.y_diario.columns

        for activo in tickers_a_graficar:
            vol_movil = self.y_diario[activo].rolling(ventana).std() * np.sqrt(252)
            vol_total = self.y_diario[activo].std() * np.sqrt(252)

            plt.figure(figsize=(10, 4))
            plt.plot(vol_movil, label=f'Volatilidad Móvil ({ventana}d)', color='#1f77b4')
            plt.axhline(vol_total, color='#d62728', linestyle='--', label=f'Volatilidad Promedio ({vol_total:.1%})')
            plt.title(f'Regímenes de Volatilidad - {activo}')
            plt.ylabel('Volatilidad Anualizada')
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(carpeta_vol, f'volatilidad_movil_{activo}.png'), dpi=300)
            plt.close()

    def graficar_correlaciones_y_clusters(self) -> None:
        """
        Genera el mapa de calor triangular de correlaciones mensuales y el dendrograma
        jerárquico aglomerativo (método de Ward) para identificar clústeres de riesgo.
        """
        corr = self.y_mensual.corr()
        # Ocultar el triángulo superior redundante de la matriz simétrica
        mask = np.triu(np.ones_like(corr, dtype=bool))

        plt.figure(figsize=(9, 7))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Matriz de Correlación Mensual')
        plt.savefig(os.path.join(self.output_dir, 'correlaciones.png'), dpi=300, bbox_inches='tight')
        plt.close('all')

        # rp.plot_clusters crea su propia figura con colorbar; no usar plt.figure() ni tight_layout()
        ax = rp.plot_clusters(returns=self.y_mensual, codependence='pearson', linkage='ward')
        fig_cluster = ax.figure if hasattr(ax, 'figure') else plt.gcf()
        fig_cluster.savefig(os.path.join(self.output_dir, 'clusters_activos.png'), dpi=300, bbox_inches='tight')
        plt.close('all')

    def diagnosticar_matriz_covarianza(self, ventana_meses: int | None = None) -> pd.DataFrame:
        """
        Evalúa la estabilidad numérica de la matriz de covarianzas muestral (ddof=1)
        frente al tamaño de muestra T y número de activos N (Benninga Cap. 8).

        Si `ventana_meses` es None, calcula automáticamente una ventana segura
        (T >= 2 * N y mínimo 12 meses) coherente con BacktestEngine.

        Por qué importa:
        - Si T es cercano o menor a N (ej. 12 meses para 13 activos), la matriz es singular o mal condicionada.
        - Un Número de Condición (Condition Number) > 100 indica alta sensibilidad al ruido
          al invertir la matriz (Sigma^-1) en optimización Media-Varianza, justificando
          el uso de Risk Parity, Black-Litterman o estimadores Shrinkage (Ledoit-Wolf).
        """
        T_total, N = self.y_mensual.shape

        # Resolver ventana automáticamente si viene en None desde config.VENTANA_EST_MESES
        if ventana_meses is None:
            ventana_auto = max(12, N * 2)
            max_permitido = max(12, T_total - 6)
            ventana_meses = min(ventana_auto, max_permitido)

        cov_completa = self.y_mensual.cov(ddof=1) * 12
        cov_ventana = self.y_mensual.tail(ventana_meses).cov(ddof=1) * 12

        cond_completa = float(np.linalg.cond(cov_completa.values))
        cond_ventana = float(np.linalg.cond(cov_ventana.values))

        diagnostico = pd.DataFrame([
            {
                'Muestra': f'Historial Completo (T={T_total} meses, N={N})',
                'Ratio_T_sobre_N': round(T_total / N, 2),
                'Numero_Condicion': round(cond_completa, 2),
                'Estado_Numerico': 'Estable' if cond_completa < 100 else 'Mal Condicionada (Usar Shrinkage/RP)'
            },
            {
                'Muestra': f'Ventana Backtest (T={ventana_meses} meses, N={N})',
                'Ratio_T_sobre_N': round(ventana_meses / N, 2),
                'Numero_Condicion': round(cond_ventana, 2),
                'Estado_Numerico': 'Estable' if cond_ventana < 100 else 'Crítica / Casi Singular (Usar Shrinkage/RP)'
            }
        ]).set_index('Muestra')

        diagnostico.to_excel(os.path.join(self.output_dir, 'diagnostico_covarianza_benninga.xlsx'))
        return diagnostico

    def analizar_regresion_mercado(self, benchmark_diario: pd.Series) -> pd.DataFrame:
        """
        Ejecuta una regresión lineal OLS (modelo de mercado) de cada activo contra el SPY
        para descomponer su varianza en riesgo sistemático (R²) e idiosincrático (1 - R²).

        Args:
            benchmark_diario (pd.Series): Serie de retornos diarios del índice de referencia.

        Returns:
            pd.DataFrame: Tabla indexada por 'Ticker' con Alpha anual (%), Beta, R² (%),
                Riesgo Idiosincrático (%) y p-value de la pendiente.
        """
        alineado = self.y_diario.join(benchmark_diario.rename('MKT'), how='inner').dropna()
        mkt = alineado['MKT']
        resultados = []

        for ticker in self.y_diario.columns:
            slope, intercept, r_val, p_val, _ = stats.linregress(mkt, alineado[ticker])
            r2 = r_val ** 2
            resultados.append({
                'Ticker': ticker,
                'Alpha_Anual (%)': intercept * 252 * 100,
                'Beta': slope,
                'Riesgo_Sistematico_R2 (%)': r2 * 100,
                'Riesgo_Idiosincratico (%)': (1 - r2) * 100,
                'P_Value_Beta': p_val
            })

        df_reg = pd.DataFrame(resultados).set_index('Ticker').round(3)
        df_reg.to_excel(os.path.join(self.output_dir, 'diagnostico_beta_r2.xlsx'))
        return df_reg

    def analizar_incertidumbre_estimacion(self) -> pd.DataFrame:
        """
        Calcula el error estándar de la media muestral (SE = sigma / sqrt(T_años)),
        la asimetría (skewness) y el exceso de curtosis de cada activo para evidenciar
        el riesgo de estimación en los retornos esperados y la presencia de colas pesadas.

        Returns:
            pd.DataFrame: Tabla exportada a 'incertidumbre_estimacion.xlsx'.
        """
        T = len(self.y_mensual)
        mu_anual = self.y_mensual.mean() * 12
        vol_anual = self.y_mensual.std() * np.sqrt(12)
        se_anual = vol_anual / np.sqrt(T / 12)

        df_est = pd.DataFrame({
            'Retorno_Anual (%)': mu_anual * 100,
            'Volatilidad_Anual (%)': vol_anual * 100,
            'Error_Estandar_Media (%)': se_anual * 100,
            'Asimetria (Skew)': self.y_mensual.skew(),
            'Curtosis (Exceso)': self.y_mensual.kurt()
        }).round(2)

        df_est.to_excel(os.path.join(self.output_dir, 'incertidumbre_estimacion.xlsx'))
        return df_est

    def evaluar_mejora_portafolio(
        self,
        pesos_base: pd.Series,
        tickers_candidatos: list[str],
        start_date: str,
        rf_anual: float = 0.04
    ) -> pd.DataFrame:
        """
        Evalúa si la incorporación marginal de activos externos mejora el Ratio de Sharpe
        de la cartera base mediante la Portfolio Improvement Rule (Luehrman):
            E(r_candidato) > Rf + Beta_{candidato, base} * [E(r_base) - Rf]

        Args:
            pesos_base (pd.Series): Ponderaciones de la cartera de referencia.
            tickers_candidatos (list[str]): Activos externos a evaluar (ej. ['GLD', 'TLT']).
            start_date (str): Fecha inicial para descargar el histórico de los candidatos.
            rf_anual (float, optional): Tasa libre de riesgo anualizada.

        Returns:
            pd.DataFrame: Evaluación comparativa exportada a 'portfolio_improvement_rule.xlsx'.
        """
        # Construir serie mensual histórica de la cartera base
        ret_p = (self.y_mensual[pesos_base.index] @ pesos_base).rename('Portafolio_Base')
        mu_p = ret_p.mean() * 12
        var_p = ret_p.var() * 12

        # Descargar y convertir a retornos mensuales los activos candidatos
        raw = yf.download(tickers_candidatos, start=start_date, auto_adjust=True, progress=False)['Close']
        if isinstance(raw, pd.Series):
            raw = raw.to_frame(name=tickers_candidatos[0])

        ret_cand_mensual = raw.resample('ME').last().pct_change().dropna()
        alineado = ret_cand_mensual.join(ret_p, how='inner').dropna()

        evaluaciones = []
        for ticker in tickers_candidatos:
            if ticker not in alineado.columns:
                continue
            r_x = alineado[ticker]
            r_base = alineado['Portafolio_Base']

            # Calcular la Beta del candidato respecto al portafolio base (no respecto al SPY)
            cov_xp = np.cov(r_x, r_base)[0, 1] * 12
            beta_xp = cov_xp / var_p

            # Umbral mínimo de retorno exigido para incrementar el Ratio de Sharpe
            ret_requerido = rf_anual + beta_xp * (mu_p - rf_anual)
            ret_observado = r_x.mean() * 12
            spread = ret_observado - ret_requerido

            evaluaciones.append({
                'Candidato': ticker,
                'Beta_vs_Portafolio': round(beta_xp, 3),
                'Retorno_Requerido (%)': round(ret_requerido * 100, 2),
                'Retorno_Observado (%)': round(ret_observado * 100, 2),
                'Exceso_Sobre_Umbral (%)': round(spread * 100, 2),
                'Mejora_Sharpe': 'SÍ (Incorporar)' if spread > 0 else 'NO (Descartar)'
            })

        df_mejora = pd.DataFrame(evaluaciones).set_index('Candidato')
        df_mejora.to_excel(os.path.join(self.output_dir, 'portfolio_improvement_rule.xlsx'))
        return df_mejora

    def analizar_altman_zscore(self, df_fundamentales: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula el Altman Z-Score clásico para empresas públicas cotizadas:
            Z = 1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5

        Donde:
        - X1 = Working Capital / Total Assets (Liquidez a corto plazo)
        - X2 = Retained Earnings / Total Assets (Rentabilidad acumulada)
        - X3 = EBIT / Total Assets (Eficiencia operativa)
        - X4 = Market Cap / Total Liabilities (Solvencia de mercado)
        - X5 = Revenue / Total Assets (Rotación de activos)

        Umbrales de clasificación:
        - Z > 2.99: Zona Segura
        - 1.81 <= Z <= 2.99: Zona Gris (Precaución)
        - Z < 1.81: Zona de Peligro (Alto estrés financiero)

        Args:
            df_fundamentales (pd.DataFrame): Tabla contable generada por `DataHandler`.

        Returns:
            pd.DataFrame: Ratios individuales, Z-Score y clasificación exportados a Excel.
        """
        df = df_fundamentales.copy()

        df['X1_Liquidez'] = df['Working_Capital'] / df['Total_Assets']
        df['X2_Retenidas'] = df['Retained_Earnings'] / df['Total_Assets']
        df['X3_EBIT'] = df['EBIT'] / df['Total_Assets']
        df['X4_Solvencia_Mkt'] = df['Market_Cap'] / df['Total_Liabilities']
        df['X5_Rotacion'] = df['Revenue'] / df['Total_Assets']

        df['Altman_Z_Score'] = (
            1.2 * df['X1_Liquidez'] +
            1.4 * df['X2_Retenidas'] +
            3.3 * df['X3_EBIT'] +
            0.6 * df['X4_Solvencia_Mkt'] +
            1.0 * df['X5_Rotacion']
        )

        def _clasificar(z: float) -> str:
            if pd.isna(z):
                return 'Sin Datos'
            elif z > 2.99:
                return 'Zona Segura (> 2.99)'
            elif z >= 1.81:
                return 'Zona Gris (1.81 - 2.99)'
            else:
                return 'Zona de Peligro (< 1.81)'

        df['Clasificacion_Solvencia'] = df['Altman_Z_Score'].apply(_clasificar)

        columnas_reporte = [
            'X1_Liquidez', 'X2_Retenidas', 'X3_EBIT',
            'X4_Solvencia_Mkt', 'X5_Rotacion',
            'Altman_Z_Score', 'Clasificacion_Solvencia'
        ]
        resultado = df[columnas_reporte].round(3)
        resultado.to_excel(os.path.join(self.output_dir, 'diagnostico_altman_zscore.xlsx'))
        return resultado

    def graficar_riesgo_retorno(self, abrir_navegador: bool = True) -> pd.DataFrame:
        """
        Genera un gráfico interactivo en Plotly (Volatilidad Anual vs. Retorno Anual)
        para visualizar la ubicación individual de los activos en el plano media-varianza.

        Args:
            abrir_navegador (bool, optional): Si es True, despliega el HTML interactivo
                en el navegador predeterminado.

        Returns:
            pd.DataFrame: Tabla con retorno y volatilidad anualizados por ticker.
        """
        df_graph = pd.DataFrame({
            'Retorno Anual (%)': self.y_diario.mean() * 252 * 100,
            'Volatilidad Anual (%)': self.y_diario.std() * np.sqrt(252) * 100
        })

        fig = px.scatter(
            df_graph,
            x='Volatilidad Anual (%)',
            y='Retorno Anual (%)',
            symbol=df_graph.index,
            text=df_graph.index,
            color=df_graph.index,
            title='Mapa de Rentabilidad vs. Riesgo Anualizado'
        )
        fig.update_traces(textposition='top center', marker=dict(size=12))
        fig.update_layout(template='plotly_white', showlegend=True)

        if self.output_dir:
            fig.write_html(os.path.join(self.output_dir, 'riesgo_retorno.html'))

        if abrir_navegador:
            fig.show()

        return df_graph

    def exportar_estadisticas_descriptivas(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Calcula y exporta a Excel la media, desviación estándar, cuartiles (25%, 50%, 75%)
        y percentiles extremos (5%, 95%) de los retornos diarios y mensuales de todos los activos.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame]: Tablas resumen diaria y mensual.
        """
        percentiles = [0.05, 0.25, 0.50, 0.75, 0.95]

        # Resumen diario + métricas anualizadas
        desc_diario = self.y_diario.describe(percentiles=percentiles).T
        desc_diario['Retorno_Anualizado'] = self.y_diario.mean() * 252
        desc_diario['Volatilidad_Anualizada'] = self.y_diario.std() * np.sqrt(252)

        # Resumen mensual + métricas anualizadas
        desc_mensual = self.y_mensual.describe(percentiles=percentiles).T
        desc_mensual['Retorno_Anualizado'] = self.y_mensual.mean() * 12
        desc_mensual['Volatilidad_Anualizada'] = self.y_mensual.std() * np.sqrt(12)

        # Renombrar columnas estadísticas al español para presentación ejecutiva
        nombres_cols = {
            'count': 'Observaciones',
            'mean': 'Media',
            'std': 'Desv_Estandar',
            'min': 'Minimo_Peor_Caida',
            '5%': 'Percentil_5%_(VaR_95)',
            '25%': 'Cuartil_1_(25%)',
            '50%': 'Mediana_Q2_(50%)',
            '75%': 'Cuartil_3_(75%)',
            '95%': 'Percentil_95%',
            'max': 'Maximo_Mejor_Subida'
        }
        desc_diario = desc_diario.rename(columns=nombres_cols)
        desc_mensual = desc_mensual.rename(columns=nombres_cols)

        if self.output_dir:
            ruta_excel = os.path.join(self.output_dir, 'estadisticas_descriptivas.xlsx')
            with pd.ExcelWriter(ruta_excel, engine='openpyxl') as writer:
                desc_diario.round(4).to_excel(writer, sheet_name='Retornos_Diarios')
                desc_mensual.round(4).to_excel(writer, sheet_name='Retornos_Mensuales')

        return desc_diario, desc_mensual

    def graficar_histogramas_retornos(self) -> None:
        """
        Genera el histograma empírico de frecuencias de retornos mensuales para cada activo
        con líneas verticales de Media, Mediana (Q2) y Percentil 5% (VaR 95%)
        dentro de la subcarpeta `outputs/distribuciones/`.
        """
        carpeta_dist = os.path.join(self.output_dir, 'distribuciones')
        os.makedirs(carpeta_dist, exist_ok=True)

        for activo in self.y_mensual.columns:
            serie = self.y_mensual[activo].dropna() * 100  # Escalar a porcentaje (%)
            media = float(serie.mean())
            mediana = float(serie.median())
            var_95 = float(np.percentile(serie, 5))

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(serie, bins='auto', color='#2ca02c', edgecolor='black', alpha=0.65)
            ax.axvline(media, color='#1f77b4', linestyle='-', linewidth=1.8, label=f'Media: {media:.2f}%')
            ax.axvline(mediana, color='orange', linestyle='--', linewidth=1.8, label=f'Mediana (Q2): {mediana:.2f}%')
            ax.axvline(var_95, color='#d62728', linestyle=':', linewidth=2.0,
                       label=f'Percentil 5% (VaR 95%): {var_95:.2f}%')

            ax.set_title(f'Histograma de Retornos Mensuales - {activo}')
            ax.set_xlabel('Retorno Mensual (%)')
            ax.set_ylabel('Frecuencia (Meses)')
            ax.legend(loc='upper right')
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(carpeta_dist, f'histograma_{activo}.png'), dpi=300)
            plt.close(fig)

    def graficar_altman_zscore(self, df_zscore: pd.DataFrame) -> None:
        """
        Grafica el Altman Z-Score de todos los activos en barras horizontales,
        codificadas por color según los umbrales de solvencia (Zona Segura, Gris y de Peligro).

        Args:
            df_zscore (pd.DataFrame): Tabla generada por `analizar_altman_zscore()`.
        """
        df_plot = df_zscore.dropna(subset=['Altman_Z_Score']).sort_values('Altman_Z_Score', ascending=True)
        valores = df_plot['Altman_Z_Score']
        tickers = df_plot.index

        colores = [
            '#d62728' if z < 1.81 else ('#ff7f0e' if z <= 2.99 else '#2ca02c')
            for z in valores
        ]

        fig, ax = plt.subplots(figsize=(10, 5.5))
        barras = ax.barh(tickers, valores, color=colores, edgecolor='black', alpha=0.82)

        ax.axvline(1.81, color='#d62728', linestyle='--', linewidth=1.6, label='Umbral Peligro (Z = 1.81)')
        ax.axvline(2.99, color='#2ca02c', linestyle='--', linewidth=1.6, label='Umbral Zona Segura (Z = 2.99)')
        ax.bar_label(barras, fmt='%.2f', padding=5, fontsize=9, fontweight='bold')

        ax.set_xlim(0, max(valores) * 1.15)
        ax.set_title('Diagnóstico Fundamental de Solvencia: Altman Z-Score')
        ax.set_xlabel('Altman Z-Score')
        ax.set_ylabel('Activos')
        ax.legend(loc='lower right')
        ax.grid(axis='x', alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'altman_zscore_solvencia.png'), dpi=300)
        plt.close(fig)

    def graficar_incertidumbre_y_no_normalidad(self, df_incertidumbre: pd.DataFrame) -> None:
        """
        Genera un panel doble a partir de la tabla de incertidumbre de estimación
        y lo guarda en 'outputs/incertidumbre_y_no_normalidad.png':
        1. Izquierda: Forest Plot del Retorno Anual con barras de Error Estándar (±1 SE).
        2. Derecha: Mapa de Asimetría (Skew) vs. Curtosis en Exceso respecto a la Normal (0,0).

        Args:
            df_incertidumbre (pd.DataFrame): Tabla generada por `analizar_incertidumbre_estimacion()`.
        """
        df_plot = df_incertidumbre.copy()
        if 'Ticker' in df_plot.columns:
            df_plot = df_plot.set_index('Ticker')

        df_ord = df_plot.sort_values('Retorno_Anual (%)', ascending=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # --- PANEL 1: FOREST PLOT DE RETORNO ANUAL ± ERROR ESTÁNDAR ---
        y_pos = np.arange(len(df_ord))
        ax1.errorbar(
            df_ord['Retorno_Anual (%)'],
            y_pos,
            xerr=df_ord['Error_Estandar_Media (%)'],
            fmt='o',
            color='#1f77b4',
            ecolor='#7f7f7f',
            elinewidth=2,
            capsize=4,
            markersize=7,
            label='Retorno Anual ± 1 Error Estándar'
        )
        ax1.axvline(0, color='#d62728', linestyle='--', linewidth=1.2, alpha=0.8,
                    label='Retorno 0% (Zona de Incertidumbre)')
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(df_ord.index, fontweight='bold')
        ax1.set_xlabel('Retorno Anual Esperado (%)')
        ax1.set_title('Incertidumbre de Estimación (Media ± Error Estándar)')
        ax1.legend(loc='lower right', fontsize=8.5)
        ax1.grid(alpha=0.3)

        # --- PANEL 2: MAPA DE NO-NORMALIDAD (SKEW VS. EXCESO DE CURTOSIS) ---
        ax2.scatter(
            df_plot['Asimetria (Skew)'],
            df_plot['Curtosis (Exceso)'],
            s=95,
            color='#ff7f0e',
            edgecolor='black',
            alpha=0.85,
            zorder=3
        )

        # Líneas de referencia de distribución Normal Gaussiana (Skew = 0, Exceso Curtosis = 0)
        ax2.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.6)
        ax2.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.6)
        ax2.axhline(3, color='#d62728', linestyle=':', linewidth=1.2, alpha=0.7,
                    label='Alerta Colas Pesadas (Curtosis > 3)')

        for ticker, fila in df_plot.iterrows():
            ax2.annotate(
                ticker,
                (fila['Asimetria (Skew)'], fila['Curtosis (Exceso)']),
                xytext=(6, 4),
                textcoords='offset points',
                fontsize=9,
                fontweight='bold'
            )

        ax2.set_xlabel('Asimetría / Skew (< 0 Caídas Bruscas | > 0 Rebotes Explosivos)')
        ax2.set_ylabel('Curtosis en Exceso (> 0 Colas Pesadas)')
        ax2.set_title('Diagnóstico de No-Normalidad (Desviación vs. Campana de Gauss)')
        ax2.legend(loc='upper left', fontsize=8.5)
        ax2.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'incertidumbre_y_no_normalidad.png'), dpi=300)
        plt.close(fig)

    def graficar_beta_y_r2(self, df_reg: pd.DataFrame) -> None:
        """
        Grafica en un panel doble el Beta contra SPY (izquierda) y la descomposición
        de varianza entre Riesgo Sistemático (R²) e Idiosincrático (1 - R²) (derecha).

        Args:
            df_reg (pd.DataFrame): Tabla generada por `analizar_regresion_mercado()`.
        """
        df_plot = df_reg.sort_values('Beta', ascending=True)
        tickers = df_plot.index
        betas = df_plot['Beta']
        r2 = df_plot['Riesgo_Sistematico_R2 (%)']
        idio = df_plot['Riesgo_Idiosincratico (%)']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

        # --- PANEL 1: BETA CONTRA SPY ---
        barras_beta = ax1.barh(tickers, betas, color='#1f77b4', edgecolor='black', alpha=0.82)
        ax1.axvline(1.0, color='#d62728', linestyle='--', linewidth=1.6, label='Mercado (SPY = 1.0)')
        ax1.bar_label(barras_beta, fmt='%.2f', padding=4, fontsize=9, fontweight='bold')
        ax1.set_xlim(0, max(betas) * 1.18)
        ax1.set_xlabel('Sensibilidad Direccional (Beta vs. SPY)')
        ax1.set_title('Riesgo Sistemático (Beta)')
        ax1.legend(loc='lower right')
        ax1.grid(axis='x', alpha=0.3)

        # --- PANEL 2: DESCOMPOSICIÓN R² VS. RIESGO IDIOSINCRÁTICO ---
        ax2.barh(tickers, r2, color='#2ca02c', edgecolor='black', alpha=0.82, label='Varianza Explicada por SPY (R²)')
        ax2.barh(tickers, idio, left=r2, color='#d3d3d3', edgecolor='black', alpha=0.82,
                 label='Riesgo Propio / Empresa (1 - R²)')

        # Etiquetar porcentajes internos dentro de cada segmento si hay espacio suficiente (>= 12%)
        for i, (val_r2, val_idio) in enumerate(zip(r2, idio)):
            if val_r2 >= 12:
                ax2.text(val_r2 / 2, i, f'{val_r2:.1f}%', va='center', ha='center', fontsize=8.5, fontweight='bold',
                         color='white')
            if val_idio >= 12:
                ax2.text(val_r2 + val_idio / 2, i, f'{val_idio:.1f}%', va='center', ha='center', fontsize=8.5,
                         fontweight='bold', color='black')

        ax2.set_xlim(0, 100)
        ax2.set_xlabel('Porcentaje de Varianza Total (%)')
        ax2.set_title('Descomposición de Varianza: Mercado vs. Empresa')
        ax2.legend(loc='lower right')
        ax2.grid(axis='x', alpha=0.3)

        fig.suptitle('Diagnóstico de Riesgo Sistemático (Beta vs. R² contra SPY)', fontsize=13, fontweight='bold')
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'diagnostico_beta_r2.png'), dpi=300)
        plt.close(fig)

    def graficar_mejora_portafolio(self, df_mejora: pd.DataFrame) -> None:
        """
        Grafica el exceso de retorno sobre el umbral requerido (Portfolio Improvement Rule).
        Valores > 0 (verde) incrementan el Ratio de Sharpe de la cartera base al incorporarse.

        Args:
            df_mejora (pd.DataFrame): Tabla generada por `evaluar_mejora_portafolio()`.
        """
        df_plot = df_mejora.sort_values('Exceso_Sobre_Umbral (%)', ascending=True)
        tickers = df_plot.index
        spreads = df_plot['Exceso_Sobre_Umbral (%)']
        colores = ['#2ca02c' if s > 0 else '#d62728' for s in spreads]

        fig, ax = plt.subplots(figsize=(9.5, 5))
        barras = ax.barh(tickers, spreads, color=colores, edgecolor='black', alpha=0.82)
        ax.axvline(0, color='black', linestyle='-', linewidth=1.2)

        ax.bar_label(barras, fmt='%+.2f%%', padding=5, fontsize=9.5, fontweight='bold')
        margen = max(abs(spreads.min()), abs(spreads.max())) * 0.22
        ax.set_xlim(min(0, spreads.min()) - margen, max(0, spreads.max()) + margen)

        ax.set_title('Portfolio Improvement Rule: Exceso sobre Retorno Requerido (Δ Sharpe)')
        ax.set_xlabel('Exceso sobre Umbral CAPM vs. Cartera Base (%)')
        ax.set_ylabel('Candidatos Externos')
        ax.grid(axis='x', alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'portfolio_improvement_rule.png'), dpi=300)
        plt.close(fig)