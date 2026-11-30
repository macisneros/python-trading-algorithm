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
        self.y_diario = y_diario
        self.y_mensual = y_mensual
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def analizar_volatilidad_movil(self, ticker: str = None, ventana: int = 22):
        """Grafica la volatilidad móvil anualizada frente a la volatilidad incondicional."""
        if ticker is None or ticker not in self.y_diario.columns:
            ticker = self.y_diario.columns[0]

        vol_movil = self.y_diario[ticker].rolling(ventana).std() * np.sqrt(252)
        vol_total = self.y_diario[ticker].std() * np.sqrt(252)

        plt.figure(figsize=(10, 4))
        plt.plot(vol_movil, label=f'Volatilidad Móvil ({ventana}d)', color='#1f77b4')
        plt.axhline(vol_total, color='#d62728', linestyle='--', label=f'Volatilidad Promedio ({vol_total:.1%})')
        plt.title(f'Regímenes de Volatilidad - {ticker}')
        plt.ylabel('Volatilidad Anualizada')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, f'volatilidad_movil_{ticker}.png'), dpi=300)
        plt.close()

    def graficar_correlaciones_y_clusters(self):
        """Genera mapa de calor triangular y dendrograma jerárquico de activos."""
        corr = self.y_mensual.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))

        plt.figure(figsize=(9, 7))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
        plt.title('Matriz de Correlación Mensual')
        plt.savefig(os.path.join(self.output_dir, 'correlaciones.png'), dpi=300, bbox_inches='tight')
        plt.close('all')

        # rp.plot_clusters crea su propia figura con colorbar; no usar plt.figure() ni plt.tight_layout()
        ax = rp.plot_clusters(returns=self.y_mensual, codependence='pearson', linkage='ward')
        fig_cluster = ax.figure if hasattr(ax, 'figure') else plt.gcf()
        fig_cluster.savefig(os.path.join(self.output_dir, 'clusters_activos.png'), dpi=300, bbox_inches='tight')
        plt.close('all')

    def diagnosticar_matriz_covarianza(self, ventana_meses: int = 12) -> pd.DataFrame:
        """
        Evalúa la estabilidad numérica de la matriz de covarianzas muestral (ddof=1)
        frente al tamaño de muestra T y número de activos N (Benninga Cap. 8).

        Por qué importa:
        - Si T es cercano a N (ej. 12 meses para 11 activos), la matriz está mal condicionada.
        - Un Número de Condición (Condition Number) > 100 indica alta sensibilidad al ruido
          al invertir la matriz (Sigma^-1) en optimización Media-Varianza, justificando
          el uso de Risk Parity, Black-Litterman o estimadores Shrinkage (Ledoit-Wolf).
        """
        T_total, N = self.y_mensual.shape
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
        """Descompone el riesgo en sistemático (R^2) e idiosincrático (1 - R^2) frente al SPY."""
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
        """Calcula el error estándar de la media muestral (SE = s / sqrt(T)), asimetría y curtosis."""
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
            tickers_candidatos: list,
            start_date: str,
            rf_anual: float = 0.04
    ) -> pd.DataFrame:
        """Evalúa candidatos externos mediante la Regla de Mejora de Portafolio (Luehrman)."""
        ret_p = (self.y_mensual[pesos_base.index] @ pesos_base).rename('Portafolio_Base')
        mu_p = ret_p.mean() * 12
        var_p = ret_p.var() * 12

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
            cov_xp = np.cov(r_x, r_base)[0, 1] * 12
            beta_xp = cov_xp / var_p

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
        Calcula el Altman Z-Score clásico para empresas públicas:
            Z = 1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5

        Donde:
        - X1 = Working Capital / Total Assets (Liquidez a corto plazo)
        - X2 = Retained Earnings / Total Assets (Rentabilidad acumulada)
        - X3 = EBIT / Total Assets (Eficiencia operativa)
        - X4 = Market Cap / Total Liabilities (Solvencia de mercado)
        - X5 = Revenue / Total Assets (Rotación de activos)

        Umbrales:
        - Z > 2.99: Zona Segura
        - 1.81 <= Z <= 2.99: Zona Gris (Precaución)
        - Z < 1.81: Zona de Peligro (Alto estrés financiero)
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

        def _clasificar(z):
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
        Calcula el retorno y volatilidad anualizados de cada activo,
        guarda el mapa interactivo en HTML y opcionalmente lo abre en el navegador.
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
        fig.update_layout(
            template='plotly_white',
            showlegend=True
        )

        if self.output_dir:
            fig.write_html(os.path.join(self.output_dir, 'riesgo_retorno.html'))

        if abrir_navegador:
            fig.show()

        return df_graph
