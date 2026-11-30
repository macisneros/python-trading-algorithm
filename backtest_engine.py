"""
Módulo de Simulación Histórica Out-of-Sample (backtest_engine.py)
----------------------------------------------------------------
Implementa el motor de backtesting algorítmico con ventana móvil (rolling window),
rebalanceo periódico, deriva diaria de pesos (drift) y modelado de costos de
transacción por rotación de cartera (turnover).
"""

import numpy as np
import pandas as pd
from portfolio_optimizer import PortfolioOptimizer


class BacktestEngine:
    """
    Motor de simulación Out-of-Sample sin sesgo de anticipación (look-ahead bias).

    Características principales:
    - Recalibra los pesos periódicamente empleando exclusivamente datos pasados
      dentro de una ventana móvil de meses.
    - Reutiliza una instancia de `PortfolioOptimizer` (con Shrinkage Ledoit-Wolf
      y EMRP estructural) para mantener consistencia matemática.
    - Simula la evolución diaria real del capital incorporando la deriva (drift)
      de los pesos por movimientos del mercado y descontando comisiones/slippage
      proporcionales a la rotación (turnover) en cada rebalanceo.
    """

    def __init__(
        self,
        y_diario: pd.DataFrame,
        y_mensual: pd.DataFrame,
        optimizer: PortfolioOptimizer,
        costo_bps: float = 5.0
    ):
        """
        Inicializa el motor de backtesting con los retornos y el optimizador.

        Args:
            y_diario (pd.DataFrame): Retornos diarios de los activos del universo.
            y_mensual (pd.DataFrame): Retornos mensuales utilizados para estimar
                covarianzas y optimizar pesos en cada ventana móvil.
            optimizer (PortfolioOptimizer): Instancia preconfigurada del optimizador.
            costo_bps (float, optional): Costo de transacción en puntos básicos (bps)
                aplicado sobre el turnover en cada rebalanceo. Por defecto es 5.0 (0.05%).
        """
        self.y_diario = y_diario
        self.y_mensual = y_mensual
        self.optimizer = optimizer
        self.costo_bps = costo_bps
        self.tickers = list(y_diario.columns)

    def ejecutar_backtest(
        self,
        modelo: str = 'RP',
        freq_meses: int = 3,
        ventana_meses: int = 12,
        P: pd.DataFrame | None = None,
        Q: pd.DataFrame | None = None
    ) -> pd.Series:
        """
        Ejecuta la simulación histórica de una estrategia con rebalanceo periódico.

        Args:
            modelo (str, optional): Estrategia a simular ('RP' para Risk Parity,
                'MinRisk' para Mínima Varianza, 'BL' para Black-Litterman o 'Sharpe'
                para Máximo Ratio de Sharpe). Por defecto es 'RP'.
            freq_meses (int, optional): Frecuencia de rebalanceo en meses
                (ej. 3 = trimestral). Por defecto es 3.
            ventana_meses (int, optional): Tamaño de la ventana móvil histórica en
                meses usada para calibrar cada rebalanceo. Por defecto es 12.
            P (pd.DataFrame | None, optional): Matriz de selección de activos para
                las opiniones de Black-Litterman (requerida si modelo == 'BL').
            Q (pd.DataFrame | None, optional): Vector de retornos esperados de las
                opiniones de Black-Litterman (requerido si modelo == 'BL').

        Returns:
            pd.Series: Serie temporal de retornos diarios netos de comisiones de la
                estrategia durante el periodo fuera de muestra (out-of-sample).
        """
        # Seleccionar los cierres de mes en los que corresponde recalibrar pesos
        fechas_reb = self.y_mensual.index[ventana_meses::freq_meses]

        # Inicializar pesos equiponderados (1/N) antes del primer rebalanceo
        pesos_actuales = np.array([1.0 / len(self.tickers)] * len(self.tickers))

        # Definir el rango diario de evaluación desde el primer rebalanceo en adelante
        fechas_eval = self.y_diario.loc[fechas_reb[0]:].index
        retornos_port = []

        # Mapear cada mes de rebalanceo a su primer día hábil disponible en y_diario
        # para ejecutar la operación al inicio del periodo sin usar datos futuros
        primeros_dias_reb = set()
        for f_reb in fechas_reb:
            dias_mes = self.y_diario[self.y_diario.index.to_period('M') == f_reb.to_period('M')].index
            if len(dias_mes) > 0:
                primeros_dias_reb.add(dias_mes[0])

        # Iterar día a día sobre todo el horizonte de evaluación out-of-sample
        for fecha in fechas_eval:
            if fecha in primeros_dias_reb:
                # Extraer únicamente los últimos `ventana_meses` disponibles hasta la fecha
                hist_m = self.y_mensual.loc[:fecha].iloc[-ventana_meses:]

                # Recalibrar pesos según el modelo seleccionado; si el solver falla,
                # conservar la asignación vigente como medida de seguridad (fallback)
                try:
                    if modelo == 'RP':
                        w_nuevo = self.optimizer.optimizar_risk_parity(datos_ventana=hist_m).values
                    elif modelo == 'MinRisk':
                        w_nuevo = self.optimizer.optimizar_min_risk(datos_ventana=hist_m).values
                    elif modelo == 'BL' and P is not None and Q is not None:
                        w_nuevo = self.optimizer.optimizar_black_litterman(P, Q, datos_ventana=hist_m).values
                    else:
                        w_nuevo = self.optimizer.optimizar_sharpe(datos_ventana=hist_m).values
                except Exception:
                    w_nuevo = pesos_actuales

                # Calcular rotación total de cartera (turnover = suma de cambios absolutos)
                # y descontar el costo de transacción en puntos básicos (1 bp = 0.0001)
                turnover = np.sum(np.abs(w_nuevo - pesos_actuales))
                costo = turnover * (self.costo_bps / 10000.0)
                pesos_actuales = w_nuevo
            else:
                # En días sin rebalanceo no se incurre en costos de transacción
                costo = 0.0

            # Calcular el retorno neto del portafolio en la jornada actual
            ret_dia = np.dot(self.y_diario.loc[fecha].values, pesos_actuales) - costo
            retornos_port.append(ret_dia)

            # Actualizar las ponderaciones al cierre del día por deriva del mercado (drift):
            # los activos que suben ganan participación relativa dentro de la cartera
            pesos_actuales = pesos_actuales * (1.0 + self.y_diario.loc[fecha].values)
            pesos_actuales /= np.sum(pesos_actuales)

        return pd.Series(retornos_port, index=fechas_eval, name=modelo)

    def calcular_equal_weight(self, ventana_meses: int = 12) -> pd.Series:
        """
        Calcula la serie de retornos diarios de una cartera equiponderada (1/N)
        alineada exactamente al mismo periodo fuera de muestra que las estrategias.

        Args:
            ventana_meses (int, optional): Número de meses iniciales excluidos
                para empatar con el arranque del backtesting. Por defecto es 12.

        Returns:
            pd.Series: Retornos diarios de la referencia Equal Weight (1/N).
        """
        fechas_reb = self.y_mensual.index[ventana_meses:]
        fechas_eval = self.y_diario.loc[fechas_reb[0]:].index

        # Asignar peso idéntico (1/N) a cada activo del universo
        w_ew = np.array([1.0 / len(self.tickers)] * len(self.tickers))
        ret_ew = (self.y_diario.loc[fechas_eval] * w_ew).sum(axis=1)
        ret_ew.name = 'Equal_Weight'

        return ret_ew