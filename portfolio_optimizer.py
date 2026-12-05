"""
Módulo de Optimización Cuantitativa de Portafolios (portfolio_optimizer.py)
--------------------------------------------------------------------------
Implementa los motores de optimización estática y analítica del sistema:
- Modelos numéricos: Media-Varianza (Max Sharpe y Min Risk), Risk Parity y
  Black-Litterman Bayesiano anclado a una prima de riesgo estructural (EMRP).
- Teoría financiera de Benninga (Cap. 8 y 9): Resolución analítica cerrada
  de la envolvente (Proposición 1), Portafolio Ortogonal Zero-Beta (Black 1972),
  Auditoría de Eficiencia Media-Varianza (Proposiciones 3-4), Teorema de Separación
  de Dos Fondos (Black) e impacto de restricciones de ventas en corto.
"""

import os
import io
import contextlib
import threading
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import riskfolio as rp
from scipy import stats

_STDOUT_LOCK = threading.Lock()


class PortfolioOptimizer:
    """
    Motor de optimización cuantitativa que encapsula Markowitz (Sharpe, MinRisk),
    Risk Parity, Black-Litterman, Teorema de Black, Proposición 1 de Benninga,
    Portafolio Zero-Beta (Black 1972) y Auditoría de Eficiencia Media-Varianza.
    """

    def __init__(
        self,
        y_mensual: pd.DataFrame,
        rf_mensual: float = 0.04 / 12,
        emrp_mensual: float = 0.055 / 12,
        method_cov: str = 'ledoit',
        output_dir: str = 'outputs'
    ):
        """
        Inicializa el optimizador con los retornos mensuales y los parámetros de riesgo.

        Args:
            y_mensual (pd.DataFrame): Matriz de retornos mensuales históricos por activo.
            rf_mensual (float, optional): Tasa libre de riesgo mensual. Por defecto 0.04/12.
            emrp_mensual (float, optional): Prima de riesgo de mercado estructural (Luehrman)
                mensualizada, usada para calibrar la aversión al riesgo (delta) en
                Black-Litterman. Por defecto 0.055/12.
            method_cov (str, optional): Estimador de matriz de covarianza ('hist' para
                muestral o 'ledoit' para Shrinkage de Ledoit-Wolf). Por defecto 'ledoit'.
            output_dir (str, optional): Directorio de salida para Excel y gráficos.
                Por defecto 'outputs'.
        """
        self.y_mensual = y_mensual
        self.rf_mensual = rf_mensual
        self.emrp_mensual = emrp_mensual
        self.method_cov = method_cov
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _crear_portafolio_base(
        self,
        datos_ventana: pd.DataFrame,
        permitir_cortos: bool = False,
        method_cov: str = None
    ) -> rp.Portfolio:
        """
        Instancia y calibra un objeto base `rp.Portfolio` de Riskfolio-Lib con los
        momentos estadísticos (media histórica y covarianza seleccionada).

        Args:
            datos_ventana (pd.DataFrame): Ventana de retornos mensuales a utilizar.
            permitir_cortos (bool, optional): Si es True, habilita posiciones cortas
                (hasta 100% corto y 200% largo). Si es False, impone restricción Long-Only.
            method_cov (str, optional): Estimador de covarianza temporal sin mutar el estado
                de la instancia (thread-safe).

        Returns:
            rp.Portfolio: Objeto de portafolio listo para ejecutar el solver.
        """
        cov_uso = self.method_cov if method_cov is None else method_cov
        port = rp.Portfolio(returns=datos_ventana)
        port.assets_stats(method_mu='hist', method_cov=cov_uso)
        port.alpha = 0.05

        if permitir_cortos:
            port.sht = True
            port.uppersht = 1.0
            port.upperlng = 2.0

        return port

    @staticmethod
    def _extraer_pesos_seguros(w, columns: pd.Index) -> pd.Series | None:
        """Valida el resultado devuelto por Riskfolio-Lib y extrae la serie de pesos."""
        if w is None or not isinstance(w, pd.DataFrame) or w.empty or 'weights' not in w.columns:
            return None
        serie = w['weights'].reindex(columns)
        if serie.isna().any() or not np.isfinite(serie.values).all():
            return None
        return serie

    @staticmethod
    def _pesos_equiponderados(columns: pd.Index) -> pd.Series:
        n = len(columns)
        return pd.Series([1.0 / n] * n, index=columns, name='weights')

    def optimizar_sharpe(
        self,
        datos_ventana: pd.DataFrame = None,
        permitir_cortos: bool = False,
        method_cov: str = None
    ) -> pd.Series:
        """
        Calcula el portafolio tangente que maximiza el Ratio de Sharpe clásico (Media-Varianza).

        Args:
            datos_ventana (pd.DataFrame, optional): Subconjunto de datos (usado en rolling
                backtest). Si es None, emplea todo `self.y_mensual`.
            permitir_cortos (bool, optional): Habilita o restringe ventas en corto.
            method_cov (str, optional): Estimador de covarianza opcional (thread-safe).

        Returns:
            pd.Series: Ponderaciones óptimas indexadas por ticker.
        """
        df = self.y_mensual if datos_ventana is None else datos_ventana
        port = self._crear_portafolio_base(df, permitir_cortos=permitir_cortos, method_cov=method_cov)
        w = port.optimization(model='Classic', rm='MV', obj='Sharpe', rf=self.rf_mensual, hist=True)
        pesos = self._extraer_pesos_seguros(w, df.columns)
        if pesos is not None:
            return pesos

        # Fallback: cuando todos los retornos esperados están bajo Rf o el solver falla, usar MinRisk / 1/N
        w_fallback = port.optimization(model='Classic', rm='MV', obj='MinRisk', rf=self.rf_mensual, hist=True)
        pesos_fb = self._extraer_pesos_seguros(w_fallback, df.columns)
        return pesos_fb if pesos_fb is not None else self._pesos_equiponderados(df.columns)

    def optimizar_min_risk(
        self,
        datos_ventana: pd.DataFrame = None,
        permitir_cortos: bool = False,
        method_cov: str = None
    ) -> pd.Series:
        """
        Calcula el Portafolio de Mínima Varianza Global (GMVP) minimizando la volatilidad
        total sin imponer un objetivo de retorno mínimo.

        Args:
            datos_ventana (pd.DataFrame, optional): Subconjunto de datos históricos.
            permitir_cortos (bool, optional): Habilita o restringe ventas en corto.
            method_cov (str, optional): Estimador de covarianza opcional (thread-safe).

        Returns:
            pd.Series: Ponderaciones óptimas indexadas por ticker.
        """
        df = self.y_mensual if datos_ventana is None else datos_ventana
        port = self._crear_portafolio_base(df, permitir_cortos=permitir_cortos, method_cov=method_cov)
        w = port.optimization(model='Classic', rm='MV', obj='MinRisk', rf=self.rf_mensual, hist=True)
        pesos = self._extraer_pesos_seguros(w, df.columns)
        return pesos if pesos is not None else self._pesos_equiponderados(df.columns)

    def optimizar_risk_parity(
            self,
            datos_ventana: pd.DataFrame = None,
            method_cov: str = None
    ) -> pd.Series:
        df = self.y_mensual if datos_ventana is None else datos_ventana
        port = self._crear_portafolio_base(df, permitir_cortos=False, method_cov=method_cov)
        w = port.rp_optimization(model='Classic', rm='MV', rf=self.rf_mensual, b=None, hist=True)
        pesos = self._extraer_pesos_seguros(w, df.columns)
        return pesos if pesos is not None else self._pesos_equiponderados(df.columns)

    def optimizar_black_litterman(
        self,
        P: pd.DataFrame,
        Q: pd.DataFrame,
        datos_ventana: pd.DataFrame = None,
        method_cov: str = None,
        emrp_mensual: float = None
    ) -> pd.Series:
        df = self.y_mensual if datos_ventana is None else datos_ventana
        n = df.shape[1]

        if P is None or Q is None or P.empty or Q.empty:
            return self._pesos_equiponderados(df.columns)

        # Alinear columnas de P al orden exacto de df y descartar filas sin exposición
        P_al = P.reindex(columns=df.columns, fill_value=0.0).reset_index(drop=True)
        Q_al = Q.reset_index(drop=True)
        mascara_valida = (P_al.abs().sum(axis=1) > 0)
        if not mascara_valida.any():
            return self._pesos_equiponderados(df.columns)
        P_al = P_al.loc[mascara_valida].reset_index(drop=True)
        Q_al = Q_al.loc[mascara_valida].reset_index(drop=True)

        port = self._crear_portafolio_base(df, permitir_cortos=False, method_cov=method_cov)
        w_eq = pd.DataFrame([1.0 / n] * n, index=df.columns, columns=['Weights'])

        cov_matrix = port.cov.values
        w_vec = w_eq.values.flatten()
        var_eq = float(w_vec.T @ cov_matrix @ w_vec)
        emrp_uso = self.emrp_mensual if emrp_mensual is None else emrp_mensual
        delta_estructural = emrp_uso / var_eq if var_eq > 0 else 2.5

        with _STDOUT_LOCK:
            with contextlib.redirect_stdout(io.StringIO()):
                port.blacklitterman_stats(
                    P=P_al,
                    Q=Q_al,
                    rf=self.rf_mensual,
                    w=w_eq,
                    delta=delta_estructural,
                    eq=True
                )

        w = port.optimization(model='BL', rm='MV', obj='Sharpe', rf=self.rf_mensual, hist=False)
        pesos = self._extraer_pesos_seguros(w, df.columns)
        if pesos is not None:
            return pesos

        w_fallback = port.optimization(model='BL', rm='MV', obj='MinRisk', rf=self.rf_mensual, hist=False)
        pesos_fb = self._extraer_pesos_seguros(w_fallback, df.columns)
        return pesos_fb if pesos_fb is not None else self._pesos_equiponderados(df.columns)

    # =========================================================================
    # MÉTODOS ANALÍTICOS BASADOS EN BENNINGA CAP. 9 (PROPOSICIONES 1 A 5)
    # =========================================================================

    def resolver_envolvente_analitica(self, constante_c_anual: float = None) -> pd.Series:
        """
        Implementa la Proposición 1 de Benninga (Cap. 9, Sec. 9.3 / 9.5):
        Calcula en un solo paso matricial cerrado el portafolio envolvente tangente
        a partir de una constante `c` (por defecto `c = rf_anual`):
            z = Sigma^-1 * (E(r) - c)
            x = z / sum(z)

        Nota: Esta solución corresponde a la frontera envolvente sin restricciones
        de ventas en corto y sirve como validador analítico exacto frente a los
        optimizadores numéricos.

        Args:
            constante_c_anual (float, optional): Tasa de referencia anualizada (intercepto).
                Si es None, utiliza `self.rf_mensual * 12`.

        Returns:
            pd.Series: Ponderaciones analíticas exactas de la envolvente.
        """
        if constante_c_anual is None:
            constante_c_anual = self.rf_mensual * 12

        mu_anual = self.y_mensual.mean().values * 12
        cov_anual = self.y_mensual.cov().values * 12

        # Resolver el sistema lineal Sigma * z = (mu - c) y normalizar pesos para sumar 1
        exceso = mu_anual - constante_c_anual
        try:
            z = np.linalg.solve(cov_anual, exceso)
        except np.linalg.LinAlgError:
            z = np.linalg.pinv(cov_anual) @ exceso

        suma_z = float(np.sum(z))
        if abs(suma_z) < 1e-12:
            # Caso degenerado (c coincide con el retorno del GMVP): usar GMVP analítico
            unos = np.ones(len(mu_anual))
            try:
                z_gmvp = np.linalg.solve(cov_anual, unos)
            except np.linalg.LinAlgError:
                z_gmvp = np.linalg.pinv(cov_anual) @ unos
            suma_gmvp = float(np.sum(z_gmvp))
            w_analitico = (
                z_gmvp / suma_gmvp if abs(suma_gmvp) >= 1e-12
                else np.full(len(mu_anual), 1.0 / len(mu_anual))
            )
        else:
            w_analitico = z / suma_z

        return pd.Series(w_analitico, index=self.y_mensual.columns, name='Envolvente_Analitico')

    def calcular_portafolio_zero_beta(self, w_eficiente: pd.Series) -> dict:
        """
        Implementa el CAPM de Beta Cero de Black (1972) (Benninga Cap. 9, Proposición 3):
        Para un portafolio envolvente/eficiente P, encuentra el portafolio ortogonal Z(P)
        sobre la frontera envolvente tal que Cov(r_P, r_Z) = 0.

        El retorno esperado de Z(P), E(r_Z), representa la 'tasa libre de riesgo implícita'
        (intercepto en el eje Y de la recta tangente a P cuando no existe activo libre de riesgo).

        Args:
            w_eficiente (pd.Series): Vector de pesos del portafolio envolvente de referencia P.

        Returns:
            dict: Diccionario con los pesos de Z(P), el retorno implícito anual (%),
                la volatilidad anual (%) y la verificación de ortogonalidad Cov(P, Z).
        """
        mu_anual = self.y_mensual.mean().values * 12
        cov_anual = self.y_mensual.cov().values * 12

        # Obtener dos portafolios base distintos sobre la envolvente (c1 = 0 y c2 != 0)
        c2 = self.rf_mensual * 12
        if abs(c2) < 1e-6:
            c2 = 0.05
        w_c0 = self.resolver_envolvente_analitica(constante_c_anual=0.0).values
        w_crf = self.resolver_envolvente_analitica(constante_c_anual=c2).values

        wp = w_eficiente.reindex(self.y_mensual.columns).fillna(0.0).values
        cov_p_c0 = float(wp.T @ cov_anual @ w_c0)
        cov_p_crf = float(wp.T @ cov_anual @ w_crf)

        # Hallar escalar alpha tal que Cov(P, alpha * w_c0 + (1 - alpha) * w_crf) = 0
        denom = cov_p_c0 - cov_p_crf
        if abs(denom) < 1e-12:
            alpha = 0.0
        else:
            alpha = -cov_p_crf / denom

        w_zb = alpha * w_c0 + (1.0 - alpha) * w_crf
        mu_zb = float(w_zb @ mu_anual)
        vol_zb = float(np.sqrt(max(float(w_zb.T @ cov_anual @ w_zb), 0.0)))
        cov_check = float(wp.T @ cov_anual @ w_zb)

        return {
            'pesos_zero_beta': pd.Series(w_zb, index=self.y_mensual.columns, name='Zero_Beta_Portfolio'),
            'retorno_implicito_rf_anual (%)': round(mu_zb * 100, 2),
            'volatilidad_zb_anual (%)': round(vol_zb * 100, 2),
            'covarianza_con_P': round(cov_check, 8)
        }

    def auditar_eficiencia_mv(self, pesos_modelos: pd.DataFrame) -> pd.DataFrame:
        """
        Implementa el Test de Eficiencia Media-Varianza de Benninga / Roll
        (Proposiciones 3 y 4, Cap. 9):
        Una cartera P es Media-Varianza eficiente si y solo si los retornos esperados
        de todos los activos individuales E(r_i) son una función lineal exacta (R^2 = 100%)
        de sus betas respecto a P:
            E(r_i) = c + Beta_{i,P} * [E(r_P) - c]

        Permite cuantificar qué tanto se desvían estrategias heurísticas (Risk Parity,
        Black-Litterman, Equal Weight) de la frontera eficiente pura de Markowitz.

        Args:
            pesos_modelos (pd.DataFrame): Tabla con los pesos de cada modelo en columnas.

        Returns:
            pd.DataFrame: Auditoría teórica exportada también a 'auditoria_eficiencia_benninga.xlsx'.
        """
        mu_activos = self.y_mensual.mean().values * 12
        cov_anual = self.y_mensual.cov().values * 12
        resultados = []

        for modelo in pesos_modelos.columns:
            wp = pesos_modelos[modelo].reindex(self.y_mensual.columns).fillna(0.0).values
            var_p = float(wp.T @ cov_anual @ wp)
            mu_p = float(wp @ mu_activos)

            if var_p <= 1e-15:
                slope, intercept, r2_eficiencia = 0.0, mu_p, 0.0
            else:
                # Calcular la beta interna de cada activo i respecto al portafolio evaluado P
                cov_i_p = cov_anual @ wp
                betas_i_p = cov_i_p / var_p

                # En el GMVP exacto todas las betas respecto a P son iguales a 1.0
                if np.ptp(betas_i_p) < 1e-12:
                    slope, intercept, r2_eficiencia = 0.0, mu_p, 0.0
                else:
                    slope, intercept, r_val, _, _ = stats.linregress(betas_i_p, mu_activos)
                    r2_eficiencia = (r_val ** 2) * 100

            resultados.append({
                'Modelo': modelo,
                'Retorno_Portafolio (%)': round(mu_p * 100, 2),
                'Intercepto_Implicito_c (%)': round(intercept * 100, 2),
                'Pendiente_Prima_Riesgo (%)': round(slope * 100, 2),
                'R2_Eficiencia_MV (%)': round(r2_eficiencia, 2),
                'Diagnostico_Teorico': (
                    'Eficiente / Cercano a Envolvente' if r2_eficiencia >= 85
                    else 'No Eficiente MV (Prioriza Diversificación/Views)'
                )
            })

        df_audit = pd.DataFrame(resultados).set_index('Modelo')
        df_audit.to_excel(os.path.join(self.output_dir, 'auditoria_eficiencia_benninga.xlsx'))
        return df_audit

    # =========================================================================
    # MÉTODOS DE FRONTERA DEL CAP. 8 Y CONSOLIDACIÓN DE REPORTES
    # =========================================================================

    def reconstruir_frontera_black(
        self,
        w_x: pd.Series,
        w_y: pd.Series,
        n_puntos: int = 25
    ) -> pd.DataFrame:
        """
        Aplica el Teorema de Black (Two-Fund Separation): genera combinaciones convexas
        entre dos portafolios eficientes `w_x` y `w_y` para trazar la frontera eficiente
        y exportar la tabla de ponderaciones interpoladas a Excel.

        Args:
            w_x (pd.Series): Primer portafolio eficiente (ej. Max Sharpe).
            w_y (pd.Series): Segundo portafolio eficiente (ej. Min Risk).
            n_puntos (int, optional): Número de combinaciones discretas entre 0 y 1.

        Returns:
            pd.DataFrame: Tabla con retorno, volatilidad, Sharpe y pesos por activo.
        """
        mu_vec = self.y_mensual.mean().values * 12
        cov_mat = self.y_mensual.cov().values * 12

        wx = w_x.reindex(self.y_mensual.columns).fillna(0.0).values
        wy = w_y.reindex(self.y_mensual.columns).fillna(0.0).values
        mu_x, mu_y = float(wx @ mu_vec), float(wy @ mu_vec)
        var_x, var_y = float(wx.T @ cov_mat @ wx), float(wy.T @ cov_mat @ wy)
        cov_xy = float(wx.T @ cov_mat @ wy)

        rf_anual = self.rf_mensual * 12
        filas = []

        for alpha in np.linspace(0.0, 1.0, n_puntos):
            mu_p = alpha * mu_x + (1 - alpha) * mu_y
            var_p = (alpha ** 2) * var_x + ((1 - alpha) ** 2) * var_y + 2 * alpha * (1 - alpha) * cov_xy
            vol_p = np.sqrt(max(var_p, 0.0))
            sharpe_p = (mu_p - rf_anual) / vol_p if vol_p > 0 else 0.0

            fila = {
                'Alpha_Peso_X': round(alpha, 3),
                'Peso_Y': round(1 - alpha, 3),
                'Retorno_Anual (%)': round(mu_p * 100, 2),
                'Volatilidad_Anual (%)': round(vol_p * 100, 2),
                'Sharpe_Ratio': round(sharpe_p, 3)
            }
            w_comb = alpha * wx + (1 - alpha) * wy
            for ticker, peso in zip(self.y_mensual.columns, w_comb):
                fila[ticker] = round(peso * 100, 2)
            filas.append(fila)

        df_black = pd.DataFrame(filas)
        df_black.to_excel(os.path.join(self.output_dir, 'frontera_teorema_black.xlsx'), index=False)
        return df_black

    def comparar_fronteras_restriccion(self, n_puntos: int = 35) -> None:
        """
        Compara visualmente la Frontera Eficiente restringida (Long-Only) frente a
        la Frontera Envolvente sin restricción de ventas en corto (Benninga Cap. 8),
        evidenciando la pérdida de eficiencia impuesta por la restricción de no negatividad.

        Args:
            n_puntos (int, optional): Resolución de puntos de cada frontera.
        """
        mu_vec = self.y_mensual.mean().values * 12
        cov_mat = self.y_mensual.cov().values * 12
        rf_anual = self.rf_mensual * 12

        def _extraer_curva(permitir_cortos: bool):
            port = self._crear_portafolio_base(self.y_mensual, permitir_cortos=permitir_cortos)
            w_front = port.efficient_frontier(model='Classic', rm='MV', points=n_puntos, rf=self.rf_mensual, hist=True)
            if w_front is None or w_front.empty:
                return [], [], 0.0
            rets, vols, sharpes = [], [], []
            for col in w_front.columns:
                w = w_front[col].reindex(self.y_mensual.columns).fillna(0.0).values
                r = float(w @ mu_vec)
                v = float(np.sqrt(max(float(w.T @ cov_mat @ w), 0.0)))
                rets.append(r * 100)
                vols.append(v * 100)
                sharpes.append((r - rf_anual) / v if v > 0 else 0.0)
            return vols, rets, (max(sharpes) if sharpes else 0.0)

        vols_long, rets_long, max_sh_long = _extraer_curva(permitir_cortos=False)
        vols_short, rets_short, max_sh_short = _extraer_curva(permitir_cortos=True)

        fig, ax = plt.subplots(figsize=(9, 6))
        if vols_short:
            ax.plot(vols_short, rets_short, linestyle='--', color='#d62728', linewidth=2,
                    label=f'Con Ventas en Corto (Max Sharpe: {max_sh_short:.2f})')
        if vols_long:
            ax.plot(vols_long, rets_long, linestyle='-', color='#1f77b4', linewidth=2.5,
                    label=f'Restringida Long-Only (Max Sharpe: {max_sh_long:.2f})')

        ax.set_title('Impacto de Restricción de Ventas en Corto (Benninga Cap. 8)')
        ax.set_xlabel('Volatilidad Anualizada (%)')
        ax.set_ylabel('Retorno Esperado Anualizado (%)')
        ax.grid(alpha=0.3)
        if vols_short or vols_long:
            ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, 'comparacion_fronteras_short_sales.png'), dpi=300)
        plt.close(fig)

    def comparar_y_exportar_modelos(self, P: pd.DataFrame, Q: pd.DataFrame) -> pd.DataFrame:
        """
        Orquesta la optimización estática de los 4 modelos principales (Max Sharpe,
        Min Risk, Risk Parity y Black-Litterman), exporta sus pesos a Excel, genera
        los gráficos de asignación (dona) y la Frontera Eficiente conjunta, y ejecuta
        los reportes complementarios de Benninga Cap. 8 y 9.

        Args:
            P (pd.DataFrame): Matriz de opiniones para Black-Litterman.
            Q (pd.DataFrame): Vector de retornos esperados mensuales para Black-Litterman.

        Returns:
            pd.DataFrame: Tabla consolidada con las ponderaciones óptimas de los 4 modelos.
        """
        w_sharpe = self.optimizar_sharpe()
        w_min = self.optimizar_min_risk()
        w_rp = self.optimizar_risk_parity()
        w_bl = self.optimizar_black_litterman(P, Q)

        tabla_pesos = pd.DataFrame({
            'Max_Sharpe': w_sharpe,
            'Min_Risk': w_min,
            'Risk_Parity': w_rp,
            'Black_Litterman': w_bl
        })
        tabla_pesos.to_excel(os.path.join(self.output_dir, 'pesos_modelos_estaticos.xlsx'))

        # Crear subcarpeta 'optimizacion' para las gráficas individuales de composición
        carpeta_opt = os.path.join(self.output_dir, 'optimizacion')
        os.makedirs(carpeta_opt, exist_ok=True)

        # 1. Gráficas de dona para los 4 modelos de optimización
        modelos_dona = {
            'dona_max_sharpe.png': (w_sharpe, 'Cartera Óptima: Media-Varianza (Max Sharpe)'),
            'dona_min_risk.png': (w_min, 'Cartera Óptima: Mínimo Riesgo'),
            'dona_risk_parity.png': (w_rp, 'Cartera Óptima: Risk Parity'),
            'dona_black_litterman.png': (w_bl, 'Cartera Óptima: Black-Litterman (Max Sharpe)')
        }

        for archivo, (pesos, titulo) in modelos_dona.items():
            pesos_pos = pesos[pesos > 0]
            if pesos_pos.empty:
                continue
            ax_pie = rp.plot_pie(
                w=pesos_pos.to_frame('weights'),
                title=titulo,
                others=0.03,
                nrow=25,
                cmap='tab20'
            )
            fig_pie = ax_pie.figure if hasattr(ax_pie, 'figure') else plt.gcf()
            fig_pie.savefig(os.path.join(carpeta_opt, archivo), dpi=300, bbox_inches='tight')
            plt.close(fig_pie)

        # 2. Frontera eficiente clásica + los 4 modelos comparados en el mismo plano
        self.graficar_frontera_modelos(tabla_pesos)

        # 3. Reportes adicionales de Benninga Cap. 8 y Cap. 9
        self.reconstruir_frontera_black(w_x=w_sharpe, w_y=w_min, n_puntos=25)
        self.comparar_fronteras_restriccion(n_puntos=35)
        self.auditar_eficiencia_mv(tabla_pesos)

        return tabla_pesos

    def graficar_frontera_modelos(self, tabla_pesos: pd.DataFrame) -> str | None:
        """
        Grafica la Frontera Eficiente clásica superponiendo los modelos en `tabla_pesos`
        y guarda `frontera_eficiente.png` en `self.output_dir`.
        """
        port = self._crear_portafolio_base(self.y_mensual, permitir_cortos=False)
        frontier = port.efficient_frontier(model='Classic', rm='MV', points=40, rf=self.rf_mensual, hist=True)
        if frontier is None or frontier.empty:
            return None

        w_sharpe = tabla_pesos['Max_Sharpe'].reindex(self.y_mensual.columns).fillna(0.0)
        ax = rp.plot_frontier(
            w_frontier=frontier,
            mu=port.mu,
            cov=port.cov,
            returns=self.y_mensual,
            w=w_sharpe.to_frame('weights'),
            label='Portafolio Tangente (Max Sharpe)',
            marker='*',
            s=18,
            c='r',
            t_factor=12
        )

        # Superponer Min Risk, Risk Parity y Black-Litterman sobre el mismo plano Riesgo-Retorno
        mu_anual = port.mu.values.flatten() * 12
        cov_anual = port.cov.values * 12

        otros_modelos = [
            ('Min_Risk', 'Mínimo Riesgo (MinRisk)', 'o', 'dodgerblue'),
            ('Risk_Parity', 'Risk Parity (Paridad de Riesgo)', 's', 'darkorange'),
            ('Black_Litterman', 'Black-Litterman (Max Sharpe)', '^', 'purple')
        ]

        for col_mod, nombre, marcador, color in otros_modelos:
            if col_mod not in tabla_pesos.columns:
                continue
            w_vec = tabla_pesos[col_mod].reindex(self.y_mensual.columns).fillna(0.0).values.flatten()
            ret_p = float(w_vec @ mu_anual)
            riesgo_p = float(np.sqrt(max(float(w_vec @ cov_anual @ w_vec), 0.0)))
            ax.scatter(
                riesgo_p, ret_p,
                marker=marcador,
                s=150,
                color=color,
                edgecolors='black',
                linewidths=1.2,
                zorder=10,
                label=nombre
            )

        ax.legend(loc='upper left', frameon=True)
        ax.set_title('Frontera Eficiente y Comparación de Modelos (Anualizado)')
        fig_frontier = ax.figure if hasattr(ax, 'figure') else plt.gcf()
        ruta_out = os.path.join(self.output_dir, 'frontera_eficiente.png')
        fig_frontier.savefig(ruta_out, dpi=300)
        plt.close(fig_frontier)
        return ruta_out