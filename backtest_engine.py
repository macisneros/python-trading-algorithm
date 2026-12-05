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
        freq_meses = max(1, int(freq_meses))

        # 2. Definir calendario de meses de rebalanceo a partir del fin de la primera ventana
        fechas_reb = self.y_mensual.index[ventana_meses::freq_meses]
        if len(fechas_reb) == 0:
            raise ValueError("No hay suficientes observaciones mensuales para generar fechas de rebalanceo.")

        # 3. Mapear cada mes de rebalanceo al primer día hábil bursátil de ese mes
        primeros_dias_lista = []
        periodos_diarios = self.y_diario.index.to_period('M')
        for f_reb in fechas_reb:
            dias_mes = self.y_diario.index[periodos_diarios == f_reb.to_period('M')]
            if len(dias_mes) > 0:
                primeros_dias_lista.append(dias_mes[0])

        if not primeros_dias_lista:
            raise ValueError("No se encontraron días bursátiles válidos para el periodo de backtesting.")

        primeros_dias_reb = set(primeros_dias_lista)

        # Inicializar pesos equiponderados (1/N) antes del primer rebalanceo
        pesos_actuales = np.array([1.0 / len(self.tickers)] * len(self.tickers), dtype=float)

        # Iniciar la evaluación diaria en el primer día hábil del primer mes de rebalanceo
        # para que el primer rebalanceo se ejecute en el día 1 y no se pierda por usar fin de mes.
        fechas_eval = self.y_diario.loc[primeros_dias_lista[0]:].index
        retornos_port = []

        turnover_acumulado = 0.0
        costo_acumulado = 0.0
        num_rebalanceos = 0

        # 4. Bucle diario de simulación (sin look-ahead bias)
        y_diario_al = self.y_diario[self.tickers]
        y_mensual_al = self.y_mensual[self.tickers]

        for fecha in fechas_eval:
            if fecha in primeros_dias_reb:
                # Extraer exclusivamente los últimos `ventana_meses` meses cerrados estrictamente antes de `fecha`
                hist_m = y_mensual_al.loc[y_mensual_al.index < fecha].iloc[-ventana_meses:]
                try:
                    if len(hist_m) < 2:
                        w_nuevo = pesos_actuales
                    elif modelo == 'RP':
                        w_nuevo = self.optimizer.optimizar_risk_parity(
                            datos_ventana=hist_m, method_cov=method_cov
                        ).reindex(self.tickers).fillna(0.0).values
                    elif modelo == 'MinRisk':
                        w_nuevo = self.optimizer.optimizar_min_risk(
                            datos_ventana=hist_m, permitir_cortos=permitir_cortos, method_cov=method_cov
                        ).reindex(self.tickers).fillna(0.0).values
                    elif modelo == 'BL':
                        w_nuevo = self.optimizer.optimizar_black_litterman(
                            P, Q, datos_ventana=hist_m, method_cov=method_cov, emrp_mensual=emrp_mensual
                        ).reindex(self.tickers).fillna(0.0).values
                    elif modelo == 'Sharpe':
                        w_nuevo = self.optimizer.optimizar_sharpe(
                            datos_ventana=hist_m, permitir_cortos=permitir_cortos, method_cov=method_cov
                        ).reindex(self.tickers).fillna(0.0).values
                    else:
                        raise ValueError(f"Modelo de backtesting no reconocido: {modelo}")
                except ValueError:
                    raise
                except Exception:
                    w_nuevo = pesos_actuales

                # Calcular rotación de cartera (turnover) y descontar costos de transacción
                turnover = float(np.sum(np.abs(w_nuevo - pesos_actuales)))
                costo = turnover * (self.costo_bps / 10000.0)
                pesos_actuales = w_nuevo.astype(float, copy=True)

                turnover_acumulado += turnover
                costo_acumulado += costo
                num_rebalanceos += 1
            else:
                costo = 0.0

            # Calcular retorno neto del portafolio en el día t
            r_dia = np.nan_to_num(y_diario_al.loc[fecha].values.astype(float), nan=0.0)
            ret_dia = float(np.dot(r_dia, pesos_actuales)) - costo
            retornos_port.append(ret_dia)

            # Actualizar ponderaciones al cierre por deriva natural del mercado (drift diario)
            pesos_drift = pesos_actuales * (1.0 + r_dia)
            suma_drift = float(np.sum(pesos_drift))
            if suma_drift > 1e-12 and np.isfinite(suma_drift):
                pesos_actuales = pesos_drift / suma_drift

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
        t_total = len(self.y_mensual)
        if t_total < 2:
            raise ValueError("Historial mensual insuficiente para backtesting (se requieren al menos 2 meses).")

        # Si el usuario especificó un número fijo de meses, acotarlo para dejar al menos 1 mes OOS
        if ventana_meses is not None:
            return max(1, min(int(ventana_meses), t_total - 1))

        # Regla empírica: al menos el doble de observaciones mensuales que activos (T >= 2 * N)
        n_activos = len(self.tickers)
        ventana_auto = max(12, n_activos * 2)

        # Tope de seguridad: asegurar meses disponibles para evaluación Out-of-Sample sin exceder t_total - 1
        max_permitido = max(1, t_total - 6) if t_total > 6 else max(1, t_total - 1)
        return max(1, min(ventana_auto, max_permitido, t_total - 1))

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
        freq_meses = max(1, int(freq_meses))
        fechas_reb = self.y_mensual.index[ventana_meses::freq_meses]
        if len(fechas_reb) == 0:
            raise ValueError("No hay suficientes observaciones mensuales para generar fechas de rebalanceo.")

        primeros_dias_lista = []
        periodos_diarios = self.y_diario.index.to_period('M')
        for f_reb in fechas_reb:
            dias_mes = self.y_diario.index[periodos_diarios == f_reb.to_period('M')]
            if len(dias_mes) > 0:
                primeros_dias_lista.append(dias_mes[0])

        if not primeros_dias_lista:
            raise ValueError("No se encontraron días bursátiles válidos para Equal Weight.")

        primeros_dias_reb = set(primeros_dias_lista)
        fechas_eval = self.y_diario.loc[primeros_dias_lista[0]:].index

        w_objetivo = np.array([1.0 / len(self.tickers)] * len(self.tickers), dtype=float)
        pesos_actuales = w_objetivo.copy()
        retornos_ew = []

        turnover_acumulado = 0.0
        costo_acumulado = 0.0
        num_rebalanceos = 0

        y_diario_al = self.y_diario[self.tickers]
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

            r_dia = np.nan_to_num(y_diario_al.loc[fecha].values.astype(float), nan=0.0)
            ret_dia = float(np.dot(r_dia, pesos_actuales)) - costo
            retornos_ew.append(ret_dia)

            pesos_drift = pesos_actuales * (1.0 + r_dia)
            suma_drift = float(np.sum(pesos_drift))
            if suma_drift > 1e-12 and np.isfinite(suma_drift):
                pesos_actuales = pesos_drift / suma_drift

        self.resumen_costos["Equal Weight"] = {
            "Rebalanceos": num_rebalanceos,
            "Turnover Total (%)": round(turnover_acumulado * 100.0, 2),
            "Costo Transacción Acum. (%)": round(costo_acumulado * 100.0, 4),
            "Bps Aplicados": self.costo_bps,
        }

        return pd.Series(retornos_ew, index=fechas_eval, name='Equal_Weight')