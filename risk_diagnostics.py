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
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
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

    def analizar_volatilidad_movil(
        self,
        ticker: str = None,
        ventana: int = 22,
        generar_individuales: bool = True
    ) -> None:
        if generar_individuales:
            carpeta_vol = os.path.join(self.output_dir, 'volatilidad')
            os.makedirs(carpeta_vol, exist_ok=True)
            tickers_a_graficar = [ticker] if (ticker and ticker in self.y_diario.columns) else self.y_diario.columns

            for activo in tickers_a_graficar:
                vol_movil = self.y_diario[activo].rolling(ventana).std() * np.sqrt(252)
                vol_total = self.y_diario[activo].std() * np.sqrt(252)

                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(vol_movil, label=f'Volatilidad Móvil ({ventana}d)', color='#1f77b4')
                ax.axhline(vol_total, color='#d62728', linestyle='--', label=f'Volatilidad Promedio ({vol_total:.1%})')
                ax.set_title(f'Regímenes de Volatilidad - {activo}')
                ax.set_ylabel('Volatilidad Anualizada')
                ax.legend()
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(os.path.join(carpeta_vol, f'volatilidad_movil_{activo}.png'), dpi=150)
                plt.close(fig)

        # Gráfica consolidada con todas las volatilidades
        if ticker is None and len(self.y_diario.columns) > 0:
            vol_movil_df = self.y_diario.rolling(ventana).std() * np.sqrt(252) * 100
            vol_anual_s = (self.y_diario.std() * np.sqrt(252) * 100).sort_values(ascending=True)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={'width_ratios': [1.6, 1]})

            for col in vol_movil_df.columns:
                ax1.plot(vol_movil_df.index, vol_movil_df[col], linewidth=1.3, alpha=0.85, label=col)
            ax1.set_title(f'Evolución de Volatilidad Móvil Anualizada ({ventana}d)')
            ax1.set_ylabel('Volatilidad Anualizada (%)')
            ax1.legend(loc='upper left', ncol=2, fontsize=8)
            ax1.grid(alpha=0.3)

            barras = ax2.barh(vol_anual_s.index, vol_anual_s.values, color='#1f77b4', edgecolor='black', alpha=0.82)
            ax2.bar_label(barras, fmt='%.1f%%', padding=4, fontsize=9, fontweight='bold')
            max_vol = float(np.nanmax(vol_anual_s.values)) if len(vol_anual_s) > 0 else 0.0
            ax2.set_xlim(0, max(max_vol * 1.18, 1.0))
            ax2.set_title('Volatilidad Anualizada Incondicional')
            ax2.set_xlabel('Volatilidad Anual (%)')
            ax2.grid(axis='x', alpha=0.3)

            fig.suptitle('Diagnóstico Comparativo de Volatilidad del Universo', fontsize=13, fontweight='bold')
            fig.tight_layout()
            fig.savefig(os.path.join(self.output_dir, 'volatilidad_comparativa.png'), dpi=150)
            plt.close(fig)

    def graficar_correlaciones_y_clusters(self, generar_heatmap_png: bool = True) -> None:
        if generar_heatmap_png:
            corr = self.y_mensual.corr()
            mask = np.triu(np.ones_like(corr, dtype=bool))

            fig, ax = plt.subplots(figsize=(9, 7))
            sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
            ax.set_title('Matriz de Correlación Mensual')
            fig.savefig(os.path.join(self.output_dir, 'correlaciones.png'), dpi=150, bbox_inches='tight')
            plt.close(fig)

        if self.y_mensual.shape[1] >= 2:
            ax = rp.plot_clusters(returns=self.y_mensual, codependence='pearson', linkage='ward')
            fig_cluster = ax.figure if hasattr(ax, 'figure') else plt.gcf()
            fig_cluster.savefig(os.path.join(self.output_dir, 'clusters_activos.png'), dpi=150, bbox_inches='tight')
            plt.close(fig_cluster)

    def diagnosticar_matriz_covarianza(self, ventana_meses: int | None = None) -> pd.DataFrame:
        T_total, N = self.y_mensual.shape

        if ventana_meses is None:
            ventana_auto = max(12, N * 2)
            max_permitido = max(1, T_total - 6) if T_total > 6 else max(1, T_total)
            ventana_meses = min(ventana_auto, max_permitido)
        else:
            ventana_meses = max(1, min(int(ventana_meses), T_total))

        sub_ventana = self.y_mensual.tail(ventana_meses)
        t_ventana = len(sub_ventana)

        def _cond_seguro(df_sub: pd.DataFrame) -> float:
            if len(df_sub) < 2 or df_sub.shape[1] == 0:
                return float('inf')
            cov_mat = (df_sub.cov(ddof=1) * 12).values
            if not np.isfinite(cov_mat).all():
                return float('inf')
            try:
                return float(np.linalg.cond(cov_mat))
            except np.linalg.LinAlgError:
                return float('inf')

        cond_completa = _cond_seguro(self.y_mensual)
        cond_ventana = _cond_seguro(sub_ventana)

        diagnostico = pd.DataFrame([
            {
                'Muestra': f'Historial Completo (T={T_total} meses, N={N})',
                'Ratio_T_sobre_N': round(T_total / N, 2) if N > 0 else 0.0,
                'Numero_Condicion': round(cond_completa, 2) if np.isfinite(cond_completa) else float('inf'),
                'Estado_Numerico': 'Estable' if (np.isfinite(cond_completa) and cond_completa < 100) else 'Mal Condicionada (Usar Shrinkage/RP)'
            },
            {
                'Muestra': f'Ventana Backtest (T={t_ventana} meses, N={N})',
                'Ratio_T_sobre_N': round(t_ventana / N, 2) if N > 0 else 0.0,
                'Numero_Condicion': round(cond_ventana, 2) if np.isfinite(cond_ventana) else float('inf'),
                'Estado_Numerico': 'Estable' if (np.isfinite(cond_ventana) and cond_ventana < 100) else 'Crítica / Casi Singular (Usar Shrinkage/RP)'
            }
        ]).set_index('Muestra')

        diagnostico.to_excel(os.path.join(self.output_dir, 'diagnostico_covarianza_benninga.xlsx'))
        return diagnostico

    def analizar_regresion_mercado(self, benchmark_diario: pd.Series) -> pd.DataFrame:
        alineado = self.y_diario.join(benchmark_diario.rename('MKT'), how='inner').dropna()
        mkt = alineado['MKT']
        mkt_valido = len(mkt) >= 2 and float(mkt.std()) > 0
        resultados = []

        for ticker in self.y_diario.columns:
            if mkt_valido:
                slope, intercept, r_val, p_val, _ = stats.linregress(mkt, alineado[ticker])
                r2 = r_val ** 2
            else:
                slope, intercept, r2, p_val = 0.0, 0.0, 0.0, np.nan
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
        T = len(self.y_mensual)
        mu_anual = self.y_mensual.mean() * 12
        vol_anual = self.y_mensual.std() * np.sqrt(12)
        se_anual = vol_anual / np.sqrt(T / 12) if T > 0 else pd.Series(np.nan, index=self.y_mensual.columns)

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
        if not tickers_candidatos:
            return pd.DataFrame(columns=[
                'Beta_vs_Portafolio', 'Retorno_Requerido (%)',
                'Retorno_Observado (%)', 'Exceso_Sobre_Umbral (%)', 'Mejora_Sharpe'
            ]).rename_axis('Candidato')

        pesos_al = pesos_base.reindex(self.y_mensual.columns).fillna(0.0)
        ret_p = (self.y_mensual @ pesos_al).rename('Portafolio_Base')

        data_raw = yf.download(tickers_candidatos, start=start_date, auto_adjust=True, progress=False, threads=False)
        if data_raw is None or data_raw.empty:
            return pd.DataFrame(columns=[
                'Beta_vs_Portafolio', 'Retorno_Requerido (%)',
                'Retorno_Observado (%)', 'Exceso_Sobre_Umbral (%)', 'Mejora_Sharpe'
            ]).rename_axis('Candidato')

        if isinstance(data_raw.columns, pd.MultiIndex):
            raw = data_raw['Close'] if 'Close' in data_raw.columns.get_level_values(0) else data_raw.xs('Close', axis=1, level=1)
        elif 'Close' in data_raw.columns:
            raw = data_raw[['Close']].rename(columns={'Close': tickers_candidatos[0]})
        else:
            raw = data_raw

        if isinstance(raw, pd.Series):
            raw = raw.to_frame(name=tickers_candidatos[0])

        ret_cand_mensual = raw.dropna(axis=1, how='all').resample('ME').last().pct_change().dropna(how='all')

        evaluaciones = []
        for ticker in tickers_candidatos:
            if ticker not in ret_cand_mensual.columns:
                continue
            par = pd.concat([ret_cand_mensual[ticker].rename('cand'), ret_p], axis=1).dropna()
            if len(par) < 2:
                continue

            r_x = par['cand']
            r_base = par['Portafolio_Base']

            # Calcular momentos de la cartera base sobre la misma muestra alineada que el candidato
            mu_p = float(r_base.mean() * 12)
            var_p = float(r_base.var(ddof=1) * 12)
            if var_p <= 1e-15:
                continue

            cov_xp = float(np.cov(r_x, r_base, ddof=1)[0, 1] * 12)
            beta_xp = cov_xp / var_p

            ret_requerido = rf_anual + beta_xp * (mu_p - rf_anual)
            ret_observado = float(r_x.mean() * 12)
            spread = ret_observado - ret_requerido

            evaluaciones.append({
                'Candidato': ticker,
                'Beta_vs_Portafolio': round(beta_xp, 3),
                'Retorno_Requerido (%)': round(ret_requerido * 100, 2),
                'Retorno_Observado (%)': round(ret_observado * 100, 2),
                'Exceso_Sobre_Umbral (%)': round(spread * 100, 2),
                'Mejora_Sharpe': 'SÍ (Incorporar)' if spread > 0 else 'NO (Descartar)'
            })

        if not evaluaciones:
            return pd.DataFrame(columns=[
                'Beta_vs_Portafolio', 'Retorno_Requerido (%)',
                'Retorno_Observado (%)', 'Exceso_Sobre_Umbral (%)', 'Mejora_Sharpe'
            ]).rename_axis('Candidato')

        df_mejora = pd.DataFrame(evaluaciones).set_index('Candidato')
        df_mejora.to_excel(os.path.join(self.output_dir, 'portfolio_improvement_rule.xlsx'))
        return df_mejora

    def analizar_altman_zscore(self, df_fundamentales: pd.DataFrame) -> pd.DataFrame:
        df = df_fundamentales.copy()
        ta = df['Total_Assets'].replace(0, np.nan)
        tl = df['Total_Liabilities'].replace(0, np.nan)

        df['X1_Liquidez'] = df['Working_Capital'] / ta
        df['X2_Retenidas'] = df['Retained_Earnings'] / ta
        df['X3_EBIT'] = df['EBIT'] / ta
        df['X4_Solvencia_Mkt'] = df['Market_Cap'] / tl
        df['X5_Rotacion'] = df['Revenue'] / ta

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

    def graficar_riesgo_retorno(self, exportar_html: bool = True) -> pd.DataFrame:
        df_graph = pd.DataFrame({
            'Retorno Anual (%)': self.y_diario.mean() * 252 * 100,
            'Volatilidad Anual (%)': self.y_diario.std() * np.sqrt(252) * 100
        })

        if exportar_html and self.output_dir:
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
            fig.write_html(os.path.join(self.output_dir, 'riesgo_retorno.html'))

        return df_graph

    def exportar_estadisticas_descriptivas(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        percentiles = [0.05, 0.25, 0.50, 0.75, 0.95]

        desc_diario = self.y_diario.describe(percentiles=percentiles).T
        desc_diario['Retorno_Anualizado'] = self.y_diario.mean() * 252
        desc_diario['Volatilidad_Anualizada'] = self.y_diario.std() * np.sqrt(252)

        desc_mensual = self.y_mensual.describe(percentiles=percentiles).T
        desc_mensual['Retorno_Anualizado'] = self.y_mensual.mean() * 12
        desc_mensual['Volatilidad_Anualizada'] = self.y_mensual.std() * np.sqrt(12)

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
        carpeta_dist = os.path.join(self.output_dir, 'distribuciones')
        os.makedirs(carpeta_dist, exist_ok=True)

        for activo in self.y_mensual.columns:
            serie = self.y_mensual[activo].dropna() * 100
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
            fig.savefig(os.path.join(carpeta_dist, f'histograma_{activo}.png'), dpi=150)
            plt.close(fig)

    def graficar_altman_zscore(self, df_zscore: pd.DataFrame) -> None:
        df_plot = df_zscore.replace([np.inf, -np.inf], np.nan).dropna(subset=['Altman_Z_Score']).sort_values('Altman_Z_Score', ascending=True)
        if df_plot.empty:
            return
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

        x_min = min(0.0, float(valores.min()) * 1.18)
        x_max = max(3.5, float(valores.max()) * 1.15)
        ax.set_xlim(x_min, x_max)
        ax.set_title('Diagnóstico Fundamental de Solvencia: Altman Z-Score')
        ax.set_xlabel('Altman Z-Score')
        ax.set_ylabel('Activos')
        ax.legend(loc='lower right')
        ax.grid(axis='x', alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'altman_zscore_solvencia.png'), dpi=150)
        plt.close(fig)

    def graficar_incertidumbre_y_no_normalidad(self, df_incertidumbre: pd.DataFrame) -> None:
        df_plot = df_incertidumbre.copy()
        if 'Ticker' in df_plot.columns:
            df_plot = df_plot.set_index('Ticker')

        df_ord = df_plot.sort_values('Retorno_Anual (%)', ascending=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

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

        ax2.scatter(
            df_plot['Asimetria (Skew)'],
            df_plot['Curtosis (Exceso)'],
            s=95,
            color='#ff7f0e',
            edgecolor='black',
            alpha=0.85,
            zorder=3
        )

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
        fig.savefig(os.path.join(self.output_dir, 'incertidumbre_y_no_normalidad.png'), dpi=150)
        plt.close(fig)

    def graficar_beta_y_r2(self, df_reg: pd.DataFrame) -> None:
        df_plot = df_reg.sort_values('Beta', ascending=True)
        tickers = df_plot.index
        betas = df_plot['Beta']
        r2 = df_plot['Riesgo_Sistematico_R2 (%)']
        idio = df_plot['Riesgo_Idiosincratico (%)']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

        barras_beta = ax1.barh(tickers, betas, color='#1f77b4', edgecolor='black', alpha=0.82)
        ax1.axvline(1.0, color='#d62728', linestyle='--', linewidth=1.6, label='Mercado (SPY = 1.0)')
        ax1.bar_label(barras_beta, fmt='%.2f', padding=4, fontsize=9, fontweight='bold')
        beta_min = min(0.0, float(betas.min()) * 1.18) if len(betas) > 0 else 0.0
        beta_max = max(1.2, float(betas.max()) * 1.18) if len(betas) > 0 else 1.2
        ax1.set_xlim(beta_min, beta_max)
        ax1.set_xlabel('Sensibilidad Direccional (Beta vs. SPY)')
        ax1.set_title('Riesgo Sistemático (Beta)')
        ax1.legend(loc='lower right')
        ax1.grid(axis='x', alpha=0.3)

        ax2.barh(tickers, r2, color='#2ca02c', edgecolor='black', alpha=0.82, label='Varianza Explicada por SPY (R²)')
        ax2.barh(tickers, idio, left=r2, color='#d3d3d3', edgecolor='black', alpha=0.82,
                 label='Riesgo Propio / Empresa (1 - R²)')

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
        fig.savefig(os.path.join(self.output_dir, 'diagnostico_beta_r2.png'), dpi=150)
        plt.close(fig)

    def graficar_mejora_portafolio(self, df_mejora: pd.DataFrame) -> None:
        if df_mejora is None or df_mejora.empty:
            return
        df_plot = df_mejora.sort_values('Exceso_Sobre_Umbral (%)', ascending=True)
        tickers = df_plot.index
        spreads = df_plot['Exceso_Sobre_Umbral (%)']
        colores = ['#2ca02c' if s > 0 else '#d62728' for s in spreads]

        fig, ax = plt.subplots(figsize=(9.5, 5))
        barras = ax.barh(tickers, spreads, color=colores, edgecolor='black', alpha=0.82)
        ax.axvline(0, color='black', linestyle='-', linewidth=1.2)

        ax.bar_label(barras, fmt='%+.2f%%', padding=5, fontsize=9.5, fontweight='bold')
        margen = max(max(abs(float(spreads.min())), abs(float(spreads.max()))) * 0.22, 0.5)
        ax.set_xlim(min(0.0, float(spreads.min())) - margen, max(0.0, float(spreads.max())) + margen)

        ax.set_title('Portfolio Improvement Rule: Exceso sobre Retorno Requerido (Δ Sharpe)')
        ax.set_xlabel('Exceso sobre Umbral CAPM vs. Cartera Base (%)')
        ax.set_ylabel('Candidatos Externos')
        ax.grid(axis='x', alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'portfolio_improvement_rule.png'), dpi=150)
        plt.close(fig)

    def _obtener_fundamentales_yahoo(self) -> pd.DataFrame:
        """Extrae balances y estados de resultados en paralelo (ThreadPoolExecutor) para Altman Z-Score."""
        def _extraer_fila(df: pd.DataFrame, claves: list[str]) -> float:
            if df is None or df.empty:
                return np.nan
            for col in df.columns:
                for clave in claves:
                    if clave in df.index and pd.notna(df.loc[clave, col]):
                        return float(df.loc[clave, col])
            return np.nan

        def _descargar_uno(ticker: str):
            try:
                tk = yf.Ticker(ticker)
                info = tk.info or {}
                if str(info.get("quoteType", "")).upper() in {"ETF", "MUTUALFUND", "INDEX", "CRYPTOCURRENCY", "CURRENCY"}:
                    return None

                bs = tk.balance_sheet
                inc = tk.income_stmt

                ta = _extraer_fila(bs, ["Total Assets"])
                tl = _extraer_fila(bs, ["Total Liabilities Net Minority Interest", "Total Liabilities"])
                if pd.isna(ta) or ta <= 0 or pd.isna(tl) or tl <= 0:
                    return None

                ca = _extraer_fila(bs, ["Current Assets", "Total Current Assets"])
                cl = _extraer_fila(bs, ["Current Liabilities", "Total Current Liabilities"])
                wc_directo = _extraer_fila(bs, ["Working Capital"])
                re = _extraer_fila(bs, ["Retained Earnings"])
                ebit = _extraer_fila(inc, ["EBIT", "Operating Income"])
                rev = _extraer_fila(inc, ["Total Revenue", "Operating Revenue"])

                mcap = info.get("marketCap", np.nan)
                if pd.isna(mcap) or not mcap:
                    try:
                        fi = getattr(tk, "fast_info", None)
                        if fi is not None:
                            mcap = fi.get("marketCap", np.nan)
                            if pd.isna(mcap) or not mcap:
                                mcap = fi.get("market_cap", np.nan)
                    except Exception:
                        mcap = np.nan

                if pd.notna(wc_directo):
                    wc = wc_directo
                elif pd.notna(ca) and pd.notna(cl):
                    wc = ca - cl
                else:
                    wc = 0.0
                return {
                    "Ticker": ticker,
                    "Working_Capital": wc,
                    "Total_Assets": ta,
                    "Retained_Earnings": re if pd.notna(re) else 0.0,
                    "EBIT": ebit if pd.notna(ebit) else 0.0,
                    "Market_Cap": float(mcap) if pd.notna(mcap) else 0.0,
                    "Total_Liabilities": tl,
                    "Revenue": rev if pd.notna(rev) else 0.0,
                }
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=8) as executor:
            filas = [r for r in executor.map(_descargar_uno, self.y_mensual.columns) if r is not None]

        if not filas:
            return pd.DataFrame()
        return pd.DataFrame(filas).set_index("Ticker")

    def ejecutar_diagnostico_completo(
        self,
        benchmark_diario: pd.Series | None = None,
        df_fundamentales: pd.DataFrame | None = None,
        ventana_vol: int = 22,
        ventana_cov_meses: int | None = None,
        modo_rapido_ui: bool = False,
    ) -> dict:
        """
        Orquesta todos los diagnósticos estadísticos, estructurales y fundamentales.
        En `modo_rapido_ui=True`, omite los PNGs individuales que la UI ya renderiza en Plotly.
        """
        resultados = {}

        # Descarga de fundamentales en paralelo en segundo plano mientras se dibujan los gráficos estadísticos
        executor_fund = None
        futuro_fund = None
        if df_fundamentales is None:
            executor_fund = ThreadPoolExecutor(max_workers=1)
            futuro_fund = executor_fund.submit(self._obtener_fundamentales_yahoo)

        self.analizar_volatilidad_movil(ventana=ventana_vol, generar_individuales=not modo_rapido_ui)
        self.graficar_correlaciones_y_clusters(generar_heatmap_png=not modo_rapido_ui)
        if not modo_rapido_ui:
            self.graficar_histogramas_retornos()
        resultados["riesgo_retorno"] = self.graficar_riesgo_retorno(exportar_html=not modo_rapido_ui)

        resultados["desc_diario"], resultados["desc_mensual"] = self.exportar_estadisticas_descriptivas()
        resultados["covarianza"] = self.diagnosticar_matriz_covarianza(ventana_meses=ventana_cov_meses)

        df_inc = self.analizar_incertidumbre_estimacion()
        self.graficar_incertidumbre_y_no_normalidad(df_inc)
        resultados["incertidumbre"] = df_inc

        if benchmark_diario is not None and not benchmark_diario.empty:
            df_reg = self.analizar_regresion_mercado(benchmark_diario)
            self.graficar_beta_y_r2(df_reg)
            resultados["regresion_mercado"] = df_reg

        if futuro_fund is not None:
            df_fundamentales = futuro_fund.result()
            executor_fund.shutdown(wait=False)

        ruta_z = os.path.join(self.output_dir, 'altman_zscore_solvencia.png')
        if df_fundamentales is not None and not df_fundamentales.empty:
            df_z = self.analizar_altman_zscore(df_fundamentales)
            self.graficar_altman_zscore(df_z)
            resultados["altman_zscore"] = df_z
        elif os.path.exists(ruta_z):
            try:
                os.remove(ruta_z)
            except OSError:
                pass

        return resultados