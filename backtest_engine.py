import numpy as np
import pandas as pd
from portfolio_optimizer import PortfolioOptimizer


class BacktestEngine:
    """
    Motor de simulación Out-of-Sample sin look-ahead bias:
    - Rebalancea periódicamente usando una ventana móvil de meses pasados.
    - Reutiliza PortfolioOptimizer (con Shrinkage Ledoit-Wolf y EMRP estructural).
    - Aplica costos de transacción (bps) sobre la rotación (turnover) y drift diario.
    """

    def __init__(
        self,
        y_diario: pd.DataFrame,
        y_mensual: pd.DataFrame,
        optimizer: PortfolioOptimizer,
        costo_bps: float = 5.0
    ):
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
        fechas_reb = self.y_mensual.index[ventana_meses::freq_meses]
        pesos_actuales = np.array([1.0 / len(self.tickers)] * len(self.tickers))
        fechas_eval = self.y_diario.loc[fechas_reb[0]:].index
        retornos_port = []

        # Identificar el primer día hábil de cada mes de rebalanceo
        primeros_dias_reb = set()
        for f_reb in fechas_reb:
            dias_mes = self.y_diario[self.y_diario.index.to_period('M') == f_reb.to_period('M')].index
            if len(dias_mes) > 0:
                primeros_dias_reb.add(dias_mes[0])

        for fecha in fechas_eval:
            if fecha in primeros_dias_reb:
                hist_m = self.y_mensual.loc[:fecha].iloc[-ventana_meses:]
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

                turnover = np.sum(np.abs(w_nuevo - pesos_actuales))
                costo = turnover * (self.costo_bps / 10000.0)
                pesos_actuales = w_nuevo
            else:
                costo = 0.0

            ret_dia = np.dot(self.y_diario.loc[fecha].values, pesos_actuales) - costo
            retornos_port.append(ret_dia)

            # Drift diario por movimiento de mercado
            pesos_actuales = pesos_actuales * (1.0 + self.y_diario.loc[fecha].values)
            pesos_actuales /= np.sum(pesos_actuales)

        return pd.Series(retornos_port, index=fechas_eval, name=modelo)

    def calcular_equal_weight(self, ventana_meses: int = 12) -> pd.Series:
        fechas_reb = self.y_mensual.index[ventana_meses:]
        fechas_eval = self.y_diario.loc[fechas_reb[0]:].index
        w_ew = np.array([1.0 / len(self.tickers)] * len(self.tickers))
        ret_ew = (self.y_diario.loc[fechas_eval] * w_ew).sum(axis=1)
        ret_ew.name = 'Equal_Weight'
        return ret_ew