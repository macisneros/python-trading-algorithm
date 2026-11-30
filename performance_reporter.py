import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


class PerformanceReporter:
    """
    Consolida resultados de backtesting, calcula ratios institucionales (Sharpe, Sortino,
    Tracking Error, Information Ratio, Alpha) y grafica la Security Market Line (SML) empírica.
    """

    def __init__(
        self,
        estrategias: dict,
        benchmark: pd.Series,
        rf_anual: float = 0.04,
        output_dir: str = 'outputs'
    ):
        self.estrategias = estrategias
        self.benchmark = benchmark.rename('SPY')
        self.rf_anual = rf_anual
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def calcular_metricas_completas(self) -> pd.DataFrame:
        """Calcula métricas absolutas y relativas al benchmark (Tracking Error, IR, Beta, Alpha)."""
        df_all = pd.DataFrame(self.estrategias).join(self.benchmark, how='inner').dropna()
        mkt = df_all['SPY']
        rf_diaria = self.rf_anual / 252

        filas = []
        for col in df_all.columns:
            r = df_all[col]
            cagr = (1 + r).prod() ** (252 / len(r)) - 1
            vol = r.std() * np.sqrt(252)
            sharpe = (cagr - self.rf_anual) / vol if vol > 0 else 0

            # Downside deviation para Sortino
            downside = r[r < rf_diaria]
            downside_vol = downside.std() * np.sqrt(252) if len(downside) > 0 else vol
            sortino = (cagr - self.rf_anual) / downside_vol if downside_vol > 0 else 0

            # Max Drawdown
            cum = (1 + r).cumprod()
            dd = (cum / cum.cummax()) - 1
            max_dd = dd.min()

            # Métricas relativas al mercado (SML & Gestión Activa)
            if col == 'SPY':
                beta, alpha_anual, te, ir = 1.0, 0.0, 0.0, 0.0
            else:
                beta, intercept, _, _, _ = stats.linregress(mkt, r)
                alpha_anual = (cagr - (self.rf_anual + beta * (
                    ((1 + mkt).prod() ** (252 / len(mkt)) - 1) - self.rf_anual
                )))
                diff = r - mkt
                te = diff.std() * np.sqrt(252)
                ir = (cagr - ((1 + mkt).prod() ** (252 / len(mkt)) - 1)) / te if te > 0 else 0

            filas.append({
                'Estrategia': col,
                'CAGR (%)': round(cagr * 100, 2),
                'Volatilidad (%)': round(vol * 100, 2),
                'Sharpe_Ratio': round(sharpe, 3),
                'Sortino_Ratio': round(sortino, 3),
                'Max_Drawdown (%)': round(max_dd * 100, 2),
                'Beta_vs_SPY': round(beta, 3),
                'Alpha_Jensen (%)': round(alpha_anual * 100, 2),
                'Tracking_Error (%)': round(te * 100, 2),
                'Information_Ratio': round(ir, 3)
            })

        return pd.DataFrame(filas).set_index('Estrategia')

    def graficar_sml_empirica(self, df_metricas: pd.DataFrame):
        """
        Grafica la Security Market Line (SML) teórica entre Rf (Beta=0) y SPY (Beta=1)
        y ubica las estrategias para evaluar generación de Alpha ex-post (Luehrman).
        """
        cagr_spy = df_metricas.loc['SPY', 'CAGR (%)'] / 100.0
        betas_grid = np.linspace(0, max(1.5, df_metricas['Beta_vs_SPY'].max() + 0.15), 100)
        sml_y = (self.rf_anual + betas_grid * (cagr_spy - self.rf_anual)) * 100

        plt.figure(figsize=(9, 6))
        plt.plot(betas_grid, sml_y, linestyle='--', color='gray', label='Security Market Line (SML)')
        plt.scatter([0], [self.rf_anual * 100], color='black', zorder=5, label=f'Tasa Libre de Riesgo ({self.rf_anual:.1%})')

        for nombre, fila in df_metricas.iterrows():
            color = '#d62728' if nombre == 'SPY' else '#1f77b4'
            plt.scatter(fila['Beta_vs_SPY'], fila['CAGR (%)'], s=90, color=color, zorder=6)
            plt.annotate(
                f" {nombre}\n (α: {fila['Alpha_Jensen (%)']:+.2f}%)",
                (fila['Beta_vs_SPY'], fila['CAGR (%)']),
                fontsize=9
            )

        plt.title('Evaluación de Eficiencia Ex-Post: Security Market Line (SML)')
        plt.xlabel('Riesgo Sistemático (Beta vs. SPY)')
        plt.ylabel('Retorno Anualizado Realizado - CAGR (%)')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'security_market_line.png'), dpi=300)
        plt.close()

    def graficar_curva_capital(self):
        """Grafica el crecimiento acumulado de $1 invertido frente al SPY."""
        df_all = pd.DataFrame(self.estrategias).join(self.benchmark, how='inner').dropna()
        curvas = (1 + df_all).cumprod()

        plt.figure(figsize=(10, 5))
        for col in curvas.columns:
            estilo = '--' if col == 'SPY' else '-'
            grosor = 2.2 if col != 'SPY' else 1.8
            plt.plot(curvas.index, curvas[col], linestyle=estilo, linewidth=grosor, label=col)

        plt.title('Evolución del Capital Acumulado Out-of-Sample (Base = 1.0)')
        plt.ylabel('Valor del Portafolio')
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'curva_capital_backtest.png'), dpi=300)
        plt.close()

    def calcular_beneficio_diversificacion(self, y_diario: pd.DataFrame, pesos_modelos: pd.DataFrame) -> pd.DataFrame:
        """Calcula el porcentaje de volatilidad eliminada por correlaciones imperfectas."""
        vols_ind = y_diario.std() * np.sqrt(252)
        cov_anual = y_diario.cov() * 252
        filas = []

        for modelo in pesos_modelos.columns:
            w = pesos_modelos[modelo].values
            vol_ponderada = float(np.dot(w, vols_ind.values))
            vol_portafolio = float(np.sqrt(w.T @ cov_anual.values @ w))
            vol_eliminada = 1.0 - (vol_portafolio / vol_ponderada) if vol_ponderada > 0 else 0.0

            filas.append({
                'Modelo': modelo,
                'Volatilidad_Ponderada_Individual (%)': round(vol_ponderada * 100, 2),
                'Volatilidad_Real_Portafolio (%)': round(vol_portafolio * 100, 2),
                'Volatilidad_Eliminada_Diversificacion (%)': round(vol_eliminada * 100, 2)
            })

        return pd.DataFrame(filas).set_index('Modelo')

    def generar_reporte_completo(self, y_diario: pd.DataFrame = None, pesos_modelos: pd.DataFrame = None):
        """Exporta todas las tablas a Excel y genera los gráficos diagnósticos."""
        df_metricas = self.calcular_metricas_completas()
        self.graficar_curva_capital()
        self.graficar_sml_empirica(df_metricas)

        ruta_excel = os.path.join(self.output_dir, 'resultados_backtesting.xlsx')
        with pd.ExcelWriter(ruta_excel) as writer:
            df_metricas.to_excel(writer, sheet_name='Metricas_Performance')
            if y_diario is not None and pesos_modelos is not None:
                df_div = self.calcular_beneficio_diversificacion(y_diario, pesos_modelos)
                df_div.to_excel(writer, sheet_name='Beneficio_Diversificacion')