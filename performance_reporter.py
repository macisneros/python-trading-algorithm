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
        df_all = pd.DataFrame(self.estrategias).join(self.benchmark, how='inner').dropna()
        mkt = df_all['SPY']
        rf_diaria = self.rf_anual / 252

        filas = []
        for col in df_all.columns:
            r = df_all[col]

            # Retorno anualizado compuesto (CAGR) y volatilidad anualizada total
            cagr = (1 + r).prod() ** (252 / len(r)) - 1
            vol = r.std() * np.sqrt(252)
            sharpe = (cagr - self.rf_anual) / vol if vol > 0 else 0

            # Desviación a la baja (downside deviation) para el Ratio de Sortino:
            # penaliza únicamente las caídas por debajo de la tasa libre de riesgo diaria
            downside = r[r < rf_diaria]
            downside_vol = downside.std() * np.sqrt(252) if len(downside) > 0 else vol
            sortino = (cagr - self.rf_anual) / downside_vol if downside_vol > 0 else 0

            # Caída máxima desde un pico histórico hasta un valle posterior (Max Drawdown)
            cum = (1 + r).cumprod()
            dd = (cum / cum.cummax()) - 1
            max_dd = dd.min()

            # Métricas relativas al mercado (CAPM / SML y Gestión Activa)
            if col == 'SPY':
                beta, alpha_anual, te, ir = 1.0, 0.0, 0.0, 0.0
            else:
                # Regresión lineal de los retornos de la cartera contra el mercado para obtener Beta
                beta, intercept, _, _, _ = stats.linregress(mkt, r)
                cagr_mkt = ((1 + mkt).prod() ** (252 / len(mkt)) - 1)

                # Alpha de Jensen ex-post: exceso de retorno sobre lo exigido por el CAPM
                alpha_anual = cagr - (self.rf_anual + beta * (cagr_mkt - self.rf_anual))

                # Tracking Error (volatilidad del diferencial de retornos frente al SPY)
                # e Information Ratio (retorno activo generado por unidad de Tracking Error)
                diff = r - mkt
                te = diff.std() * np.sqrt(252)
                ir = (cagr - cagr_mkt) / te if te > 0 else 0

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

    def graficar_sml_empirica(self, df_metricas: pd.DataFrame) -> None:
        """
        Grafica la Security Market Line (SML) teórica trazada entre Rf (Beta=0) y
        SPY (Beta=1), ubicando cada estrategia en el plano Beta vs. CAGR para
        visualizar la generación de Alpha de Jensen ex-post.

        Args:
            df_metricas (pd.DataFrame): Tabla generada por `calcular_metricas_completas()`.
        """
        cagr_spy = df_metricas.loc['SPY', 'CAGR (%)'] / 100.0
        betas_grid = np.linspace(0, max(1.5, df_metricas['Beta_vs_SPY'].max() + 0.15), 100)
        sml_y = (self.rf_anual + betas_grid * (cagr_spy - self.rf_anual)) * 100

        plt.figure(figsize=(9, 6))
        plt.plot(betas_grid, sml_y, linestyle='--', color='gray', label='Security Market Line (SML)')
        plt.scatter([0], [self.rf_anual * 100], color='black', zorder=5, label=f'Tasa Libre de Riesgo ({self.rf_anual:.1%})')

        # Graficar cada estrategia y anotar su Alpha de Jensen realizado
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

    def graficar_curva_capital(self) -> None:
        """
        Grafica el crecimiento acumulado de $1.00 invertido (curva de equidad)
        para todas las estrategias frente al índice de referencia (SPY).
        """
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

    def generar_reporte_completo(
        self,
        y_diario: pd.DataFrame = None,
        pesos_modelos: pd.DataFrame = None
    ) -> None:
        """
        Orquesta la generación de todos los entregables de desempeño: exporta las tablas
        a 'resultados_backtesting.xlsx' y guarda las gráficas PNG en `self.output_dir`.

        Args:
            y_diario (pd.DataFrame, optional): Retornos diarios para calcular el beneficio
                de diversificación. Por defecto es None.
            pesos_modelos (pd.DataFrame, optional): Pesos de los modelos estáticos para
                calcular el beneficio de diversificación. Por defecto es None.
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