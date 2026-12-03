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
        self.resumen_costos: dict[str, dict] = {}

    def ejecutar_backtest(
            self,
            modelo: str = 'RP',
            freq_meses: int = 3,
            ventana_meses: int | None = None,
            P: pd.DataFrame | None = None,
            Q: pd.DataFrame | None = None,
            method_cov: str | None = None,
            permitir_cortos: bool = False,
            emrp_mensual: float | None = None
    ) -> pd.Series:
        """
        Ejecuta la simulación histórica fuera de muestra (Out-of-Sample) para un modelo dado.

        Args:
            modelo (str): Estrategia a simular ('RP', 'MinRisk', 'BL' o 'Sharpe').
            freq_meses (int): Frecuencia de rebalanceo en meses (ej. 3 = trimestral).
            ventana_meses (int | None): Meses de historia por ventana; None activa el cálculo automático.
            P (pd.DataFrame | None): Matriz de selección de activos para Black-Litterman.
            Q (pd.DataFrame | None): Vector de retornos esperados de las views para Black-Litterman.

        Returns:
            pd.Series: Serie temporal de retornos diarios netos de comisiones de la estrategia.
        """
        # 1. Resolver tamaño de ventana móvil (automático o fijo)
        ventana_meses = self._resolver_ventana(ventana_meses)

        # 2. Definir calendario de fechas de rebalanceo a partir del fin de la primera ventana
        fechas_reb = self.y_mensual.index[ventana_meses::freq_meses]

        # Inicializar pesos equiponderados (1/N) antes del primer rebalanceo
        pesos_actuales = np.array([1.0 / len(self.tickers)] * len(self.tickers))

        # Acotar el periodo de evaluación diaria desde el primer rebalanceo en adelante
        fechas_eval = self.y_diario.loc[fechas_reb[0]:].index
        retornos_port = []

        turnover_acumulado = 0.0
        costo_acumulado = 0.0
        num_rebalanceos = 0

        # 3. Mapear cada fecha mensual de rebalanceo al primer día hábil bursátil de ese mes
        primeros_dias_reb = set()
        for f_reb in fechas_reb:
            dias_mes = self.y_diario[self.y_diario.index.to_period('M') == f_reb.to_period('M')].index
            if len(dias_mes) > 0:
                primeros_dias_reb.add(dias_mes[0])

        # 4. Bucle diario de simulación (sin look-ahead bias)
        for fecha in fechas_eval:
            if fecha in primeros_dias_reb:
                # Extraer únicamente los últimos `ventana_meses` cerrados hasta la fecha actual
                hist_m = self.y_mensual.loc[:fecha].iloc[-ventana_meses:]
                try:
                    cov_prev = self.optimizer.method_cov
                    if method_cov is not None:
                        self.optimizer.method_cov = method_cov
                    try:
                        if modelo == 'RP':
                            w_nuevo = self.optimizer.optimizar_risk_parity(
                                datos_ventana=hist_m, method_cov=method_cov
                            ).values
                        elif modelo == 'MinRisk':
                            w_nuevo = self.optimizer.optimizar_min_risk(
                                datos_ventana=hist_m, permitir_cortos=permitir_cortos
                            ).values
                        elif modelo == 'BL' and P is not None and Q is not None:
                            w_nuevo = self.optimizer.optimizar_black_litterman(
                                P, Q, datos_ventana=hist_m, method_cov=method_cov, emrp_mensual=emrp_mensual
                            ).values
                        else:
                            w_nuevo = self.optimizer.optimizar_sharpe(
                                datos_ventana=hist_m, permitir_cortos=permitir_cortos
                            ).values
                    finally:
                        self.optimizer.method_cov = cov_prev
                except Exception:
                    w_nuevo = pesos_actuales

                # Calcular rotación de cartera (turnover) y descontar costos de transacción
                turnover = float(np.sum(np.abs(w_nuevo - pesos_actuales)))
                costo = turnover * (self.costo_bps / 10000.0)
                pesos_actuales = w_nuevo

                turnover_acumulado += turnover
                costo_acumulado += costo
                num_rebalanceos += 1
            else:
                costo = 0.0

            # Calcular retorno neto del portafolio en el día t
            ret_dia = np.dot(self.y_diario.loc[fecha].values, pesos_actuales) - costo
            retornos_port.append(ret_dia)

            # Actualizar ponderaciones al cierre por deriva natural del mercado (drift diario)
            pesos_actuales = pesos_actuales * (1.0 + self.y_diario.loc[fecha].values)
            pesos_actuales /= np.sum(pesos_actuales)

        self.resumen_costos[modelo] = {
            "Rebalanceos": num_rebalanceos,
            "Turnover Total (%)": round(turnover_acumulado * 100.0, 2),
            "Costo Transacción Acum. (%)": round(costo_acumulado * 100.0, 4),
            "Bps Aplicados": self.costo_bps,
        }

        return pd.Series(retornos_port, index=fechas_eval, name=modelo)

    def _resolver_ventana(self, ventana_meses: int | None) -> int:
        """
        Determina dinámicamente el tamaño de la ventana móvil de estimación (en meses).
        Si `ventana_meses` es None, calcula una ventana segura (T >= 2 * N y mínimo 12 meses)
        para garantizar estabilidad numérica al invertir matrices de covarianza.

        Args:
            ventana_meses (int | None): Ventana fija solicitada por el usuario, o None para modo automático.

        Returns:
            int: Número de meses que se utilizarán en cada ventana de estimación.
        """
        # Si el usuario especificó un número fijo de meses, respetar ese parámetro
        if ventana_meses is not None:
            return ventana_meses

        # Regla empírica: al menos el doble de observaciones mensuales que activos (T >= 2 * N)
        n_activos = len(self.tickers)
        ventana_auto = max(12, n_activos * 2)

        # Tope de seguridad: asegurar al menos 6 meses disponibles para evaluación Out-of-Sample
        max_permitido = max(12, len(self.y_mensual) - 6)
        return min(ventana_auto, max_permitido)

    def calcular_equal_weight(
        self,
        freq_meses: int = 3,
        ventana_meses: int | None = None
    ) -> pd.Series:
        """
        Calcula la serie de retornos diarios de un portafolio equiponderado (1/N)
        con deriva diaria y rebalanceo periódico neto de costos de transacción,
        alineado exactamente con la misma fecha de inicio que `ejecutar_backtest`.

        Args:
            freq_meses (int): Frecuencia de rebalanceo en meses (por defecto 3).
            ventana_meses (int | None): Ventana de alineación inicial; None usa el cálculo automático.

        Returns:
            pd.Series: Serie temporal de retornos diarios netos del benchmark interno Equal Weight.
        """
        ventana_meses = self._resolver_ventana(ventana_meses)
        fechas_reb = self.y_mensual.index[ventana_meses::freq_meses]
        fechas_eval = self.y_diario.loc[fechas_reb[0]:].index

        w_objetivo = np.array([1.0 / len(self.tickers)] * len(self.tickers))
        pesos_actuales = w_objetivo.copy()
        retornos_ew = []

        turnover_acumulado = 0.0
        costo_acumulado = 0.0
        num_rebalanceos = 0

        primeros_dias_reb = set()
        for f_reb in fechas_reb:
            dias_mes = self.y_diario[self.y_diario.index.to_period('M') == f_reb.to_period('M')].index
            if len(dias_mes) > 0:
                primeros_dias_reb.add(dias_mes[0])

        for fecha in fechas_eval:
            if fecha in primeros_dias_reb:
                turnover = float(np.sum(np.abs(w_objetivo - pesos_actuales)))
                costo = turnover * (self.costo_bps / 10000.0)
                pesos_actuales = w_objetivo.copy()

                turnover_acumulado += turnover
                costo_acumulado += costo
                num_rebalanceos += 1
            else:
                costo = 0.0

            ret_dia = np.dot(self.y_diario.loc[fecha].values, pesos_actuales) - costo
            retornos_ew.append(ret_dia)

            pesos_actuales = pesos_actuales * (1.0 + self.y_diario.loc[fecha].values)
            pesos_actuales /= np.sum(pesos_actuales)

        self.resumen_costos["Equal Weight"] = {
            "Rebalanceos": num_rebalanceos,
            "Turnover Total (%)": round(turnover_acumulado * 100.0, 2),
            "Costo Transacción Acum. (%)": round(costo_acumulado * 100.0, 4),
            "Bps Aplicados": self.costo_bps,
        }

        return pd.Series(retornos_ew, index=fechas_eval, name='Equal_Weight')