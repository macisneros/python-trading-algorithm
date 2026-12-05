"""
Módulo de Evaluación de Desempeño y Reportes Institucionales (performance_reporter.py)
--------------------------------------------------------------------------------------
Consolida los resultados fuera de muestra (out-of-sample) del backtesting,
calcula ratios de rendimiento absoluto y ajustado al riesgo (Sharpe, Sortino,
Max Drawdown), evalúa métricas de gestión activa frente al benchmark (Beta,
Alpha de Jensen, Tracking Error, Information Ratio), cuantifica el beneficio
de diversificación y genera gráficos diagnósticos (Curva de Capital y SML).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


class PerformanceReporter:
    """
    Generador de reportes financieros y gráficos de evaluación ex-post para carteras.

    Responsabilidades:
    - Alinear cronológicamente las series de retornos diarios de las estrategias y del benchmark.
    - Calcular métricas absolutas (CAGR, Volatilidad, Sharpe, Sortino, Max Drawdown)
      y relativas al índice de referencia (Beta, Alpha de Jensen, Tracking Error, Information Ratio).
    - Graficar la Security Market Line (SML) empírica y la evolución acumulada del capital.
    - Cuantificar la reducción de volatilidad atribuible a la diversificación entre activos.
    - Exportar las tablas consolidadas a un libro de Excel estructurado.
    """

    def __init__(
        self,
        estrategias: dict,
        benchmark: pd.Series,
        rf_anual: float = 0.04,
        output_dir: str = 'outputs'
    ):
        """
        Inicializa el generador de reportes con las series de retornos y parámetros base.

        Args:
            estrategias (dict): Diccionario `{nombre_estrategia: pd.Series}` con los
                retornos diarios obtenidos en el backtesting.
            benchmark (pd.Series): Serie de retornos diarios del índice de referencia.
            rf_anual (float, optional): Tasa libre de riesgo anualizada (ej. 0.04 = 4%).
                Por defecto es 0.04.
            output_dir (str, optional): Carpeta de destino para los archivos Excel y PNG.
                Por defecto es 'outputs'.
        """
        self.estrategias = estrategias
        self.benchmark = benchmark.rename('SPY')
        self.rf_anual = rf_anual
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def calcular_metricas_completas(self) -> pd.DataFrame:
        """
        Calcula métricas de desempeño absoluto y relativo al benchmark (SPY).

        Utiliza una convención de 252 días bursátiles por año para anualizar retornos,
        volatilidades y desviaciones.

        Returns:
            pd.DataFrame: Tabla indexada por 'Estrategia' con CAGR (%), Volatilidad (%),
                Sharpe Ratio, Sortino Ratio, Max Drawdown (%), Beta vs. SPY,
                Alpha de Jensen (%), Tracking Error (%) e Information Ratio.
        """
        # Unir todas las estrategias y el benchmark sobre el mismo calendario bursátil
        estrategias_limpias = {k: v for k, v in self.estrategias.items() if k != 'SPY'}
        df_all = pd.DataFrame(estrategias_limpias).join(self.benchmark, how='inner').dropna()
        if df_all.empty:
            return pd.DataFrame(columns=[
                'CAGR (%)', 'Volatilidad (%)', 'Sharpe_Ratio', 'Sortino_Ratio',
                'Max_Drawdown (%)', 'Beta_vs_SPY', 'Alpha_Jensen (%)',
                'Tracking_Error (%)', 'Information_Ratio'
            ])

        mkt = df_all['SPY']
        rf_diaria = self.rf_anual / 252
        total_mkt = float((1 + mkt).prod())
        cagr_mkt = (total_mkt ** (252 / len(mkt)) - 1) if total_mkt > 0 else -1.0
        mkt_valido = len(mkt) >= 2 and float(mkt.std()) > 0

        filas = []
        for col in df_all.columns:
            r = df_all[col]

            # Retorno anualizado compuesto (CAGR) y volatilidad anualizada total
            total_growth = float((1 + r).prod())
            cagr = (total_growth ** (252 / len(r)) - 1) if total_growth > 0 else -1.0
            vol = float(r.std() * np.sqrt(252)) if len(r) >= 2 else 0.0
            sharpe = (cagr - self.rf_anual) / vol if vol > 0 else 0.0

            # Desviación a la baja (downside deviation / semi-desviación bajo MAR = rf_diaria):
            # promedia el déficit cuadrático sobre el total de observaciones N (Sortino & Price)
            downside_diff = np.minimum(r.values - rf_diaria, 0.0)
            downside_vol = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(252))
            sortino = (cagr - self.rf_anual) / downside_vol if downside_vol > 0 else 0.0

            # Caída máxima desde un pico histórico hasta un valle posterior (Max Drawdown)
            cum = (1 + r).cumprod()
            cum_max = cum.cummax()
            dd = np.where(cum_max > 0, (cum / cum_max) - 1, -1.0)
            max_dd = float(np.min(dd))

            # Métricas relativas al mercado (CAPM / SML y Gestión Activa)
            if col == 'SPY':
                beta, alpha_anual, te, ir = 1.0, 0.0, 0.0, 0.0
            else:
                # Regresión lineal de los retornos de la cartera contra el mercado para obtener Beta
                if mkt_valido:
                    beta, _, _, _, _ = stats.linregress(mkt, r)
                else:
                    beta = 0.0

                # Alpha de Jensen ex-post: exceso de retorno sobre lo exigido por el CAPM
                alpha_anual = cagr - (self.rf_anual + beta * (cagr_mkt - self.rf_anual))

                # Tracking Error (volatilidad del diferencial de retornos frente al SPY)
                # e Information Ratio (retorno activo generado por unidad de Tracking Error)
                diff = r - mkt
                te = float(diff.std() * np.sqrt(252)) if len(diff) >= 2 else 0.0
                ir = (cagr - cagr_mkt) / te if te > 0 else 0.0

            filas.append({
                'Estrategia': col,
                'CAGR (%)': round(cagr * 100, 2),
                'Volatilidad (%)': round(vol * 100, 2),
                'Sharpe_Ratio': round(sharpe, 3),
                'Sortino_Ratio': round(sortino, 3),
                'Max_Drawdown (%)': round(max_dd * 100, 2),
                'Beta_vs_SPY': round(float(beta), 3),
                'Alpha_Jensen (%)': round(alpha_anual * 100, 2),
                'Tracking_Error (%)': round(te * 100, 2),
                'Information_Ratio': round(ir, 3)
            })

        return pd.DataFrame(filas).set_index('Estrategia')

    def graficar_sml_empirica(self, df_metricas: pd.DataFrame) -> None:
        """
        Grafica la Security Market Line (SML) teórica trazada entre Rf (Beta=0) y
        SPY (Beta=1), ubicando cada estrategia en el plano Beta vs. CAGR para
        visualizar la generación de Alpha de Jensen ex-post.

        Args:
            df_metricas (pd.DataFrame): Tabla generada por `calcular_metricas_completas()`.
        """
        if df_metricas is None or df_metricas.empty or 'SPY' not in df_metricas.index:
            return

        cagr_spy = df_metricas.loc['SPY', 'CAGR (%)'] / 100.0
        beta_min = min(0.0, float(df_metricas['Beta_vs_SPY'].min()) - 0.15)
        beta_max = max(1.5, float(df_metricas['Beta_vs_SPY'].max()) + 0.15)
        betas_grid = np.linspace(beta_min, beta_max, 100)
        sml_y = (self.rf_anual + betas_grid * (cagr_spy - self.rf_anual)) * 100

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(betas_grid, sml_y, linestyle='--', color='gray', label='Security Market Line (SML)')
        ax.scatter([0], [self.rf_anual * 100], color='black', zorder=5, label=f'Tasa Libre de Riesgo ({self.rf_anual:.1%})')

        # Graficar cada estrategia y anotar su Alpha de Jensen realizado
        for nombre, fila in df_metricas.iterrows():
            color = '#d62728' if nombre == 'SPY' else '#1f77b4'
            ax.scatter(fila['Beta_vs_SPY'], fila['CAGR (%)'], s=90, color=color, zorder=6)
            ax.annotate(
                f" {nombre}\n (α: {fila['Alpha_Jensen (%)']:+.2f}%)",
                (fila['Beta_vs_SPY'], fila['CAGR (%)']),
                fontsize=9
            )

        ax.set_title('Evaluación de Eficiencia Ex-Post: Security Market Line (SML)')
        ax.set_xlabel('Riesgo Sistemático (Beta vs. SPY)')
        ax.set_ylabel('Retorno Anualizado Realizado - CAGR (%)')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'security_market_line.png'), dpi=300)
        plt.close(fig)

    def graficar_curva_capital(self) -> None:
        """
        Grafica el crecimiento acumulado de $1.00 invertido (curva de equidad)
        para todas las estrategias frente al índice de referencia (SPY).
        """
        estrategias_limpias = {k: v for k, v in self.estrategias.items() if k != 'SPY'}
        df_all = pd.DataFrame(estrategias_limpias).join(self.benchmark, how='inner').dropna()
        if df_all.empty:
            return
        curvas = (1 + df_all).cumprod()

        fig, ax = plt.subplots(figsize=(10, 5))
        for col in curvas.columns:
            estilo = '--' if col == 'SPY' else '-'
            grosor = 2.2 if col != 'SPY' else 1.8
            ax.plot(curvas.index, curvas[col], linestyle=estilo, linewidth=grosor, label=col)

        ax.set_title('Evolución del Capital Acumulado Out-of-Sample (Base = 1.0)')
        ax.set_ylabel('Valor del Portafolio')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'curva_capital_backtest.png'), dpi=300)
        plt.close(fig)

    def calcular_beneficio_diversificacion(
        self,
        y_diario: pd.DataFrame,
        pesos_modelos: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Cuantifica el porcentaje de volatilidad eliminada gracias a las correlaciones
        imperfectas entre los activos de cada modelo optimizado.

        Compara el promedio ponderado de las volatilidades individuales (riesgo sin
        diversificación, rho = 1) contra la volatilidad matricial real del portafolio.

        Args:
            y_diario (pd.DataFrame): Retornos diarios de los activos del universo.
            pesos_modelos (pd.DataFrame): Ponderaciones asignadas por cada modelo
                (columnas = modelos, filas = tickers).

        Returns:
            pd.DataFrame: Tabla indexada por 'Modelo' con la volatilidad ponderada individual,
                la volatilidad real de la cartera y el porcentaje de riesgo reducido.
        """
        vols_ind = y_diario.std() * np.sqrt(252)
        cov_anual = y_diario.cov() * 252
        filas = []

        for modelo in pesos_modelos.columns:
            w = pesos_modelos[modelo].reindex(y_diario.columns).fillna(0.0).values
            vol_ponderada = float(np.dot(np.abs(w), vols_ind.values))
            vol_portafolio = float(np.sqrt(max(float(w.T @ cov_anual.values @ w), 0.0)))
            vol_eliminada = 1.0 - (vol_portafolio / vol_ponderada) if vol_ponderada > 0 else 0.0

            filas.append({
                'Modelo': modelo,
                'Volatilidad_Ponderada_Individual (%)': round(vol_ponderada * 100, 2),
                'Volatilidad_Real_Portafolio (%)': round(vol_portafolio * 100, 2),
                'Volatilidad_Eliminada_Diversificacion (%)': round(vol_eliminada * 100, 2)
            })

        return pd.DataFrame(filas).set_index('Modelo')

    def generar_reporte_completo(
        self,
        y_diario: pd.DataFrame = None,
        pesos_modelos: pd.DataFrame = None
    ) -> pd.DataFrame:
        """
        Orquesta la generación de todos los entregables de desempeño: exporta las tablas
        a 'resultados_backtesting.xlsx' y guarda las gráficas PNG en `self.output_dir`.

        Args:
            y_diario (pd.DataFrame, optional): Retornos diarios para calcular el beneficio
                de diversificación. Por defecto es None.
            pesos_modelos (pd.DataFrame, optional): Pesos de los modelos estáticos para
                calcular el beneficio de diversificación. Por defecto es None.

        Returns:
            pd.DataFrame: Tabla de métricas de desempeño calculadas.
        """
        df_metricas = self.calcular_metricas_completas()
        self.graficar_curva_capital()
        self.graficar_sml_empirica(df_metricas)

        ruta_excel = os.path.join(self.output_dir, 'resultados_backtesting.xlsx')
        with pd.ExcelWriter(ruta_excel) as writer:
            df_metricas.to_excel(writer, sheet_name='Metricas_Performance')
            if y_diario is not None and pesos_modelos is not None:
                df_div = self.calcular_beneficio_diversificacion(y_diario, pesos_modelos)
                df_div.to_excel(writer, sheet_name='Beneficio_Diversificacion')
        return df_metricas