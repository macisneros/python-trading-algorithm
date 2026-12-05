"""
Módulo de Asesoría Táctica y Sincronización de Entradas (tactical_trade_advisor.py)
-----------------------------------------------------------------------------------
Conecta la asignación estratégica de capital (proveniente de Black-Litterman,
Risk Parity, Max Sharpe o Min Risk) con el timing técnico de ejecución en velas
diarias (1D) sobre un horizonte operativo trimestral.

Evalúa 9 indicadores técnicos agrupados en 4 familias (Tendencia, Momentum,
Volatilidad y Flujo/Volumen), valida 6 estrategias de entrada independientes,
calcula niveles dinámicos de Stop-Loss basados en ATR y genera tableros visuales
de decisión por modelo de portafolio.
"""

import os
import re
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D


class TacticalTradeAdvisor:
    """
    Motor táctico ampliado en velas diarias (1D), sincronizado con el horizonte
    trimestral y los pesos óptimos del framework cuantitativo (Black-Litterman / HRP).
    Evalúa 9 indicadores de 4 familias distintas y 6 estrategias de entrada.
    """

    def __init__(self, capital_total: float = 100_000.0, riesgo_por_trade: float = 0.01):
        """
        Inicializa el asesor táctico con el capital base y el parámetro de gestión de riesgo.

        Args:
            capital_total (float, optional): Capital total del portafolio en USD.
                Por defecto es 100,000.0.
            riesgo_por_trade (float, optional): Fracción máxima de capital a arriesgar
                por operación (ej. 0.01 = 1%). Por defecto es 0.01.
        """
        self.capital_total = capital_total
        self.riesgo_por_trade = riesgo_por_trade

    def _calcular_atr(
        self,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        periodo: int = 14
    ) -> float:
        """
        Calcula el Average True Range (ATR) mediante media móvil simple sobre el True Range
        para medir la volatilidad intradiaria real y dimensionar el Stop-Loss.

        Args:
            high (pd.Series): Precios máximos diarios.
            low (pd.Series): Precios mínimos diarios.
            close (pd.Series): Precios de cierre diarios.
            periodo (int, optional): Ventana de cálculo en ruedas. Por defecto es 14.

        Returns:
            float: Valor más reciente del ATR.
        """
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr_val = tr.rolling(periodo, min_periods=1).mean().iloc[-1]
        return float(atr_val) if pd.notna(atr_val) else 0.0

    def _calcular_rsi(self, close: pd.Series, periodo: int = 14) -> float:
        """
        Calcula el Índice de Fuerza Relativa (RSI) utilizando el suavizado exponencial
        de Wilder (`alpha = 1 / periodo`) para detectar sobrecompra o sobreventa.

        Args:
            close (pd.Series): Serie de precios de cierre diarios.
            periodo (int, optional): Periodo de cálculo. Por defecto es 14.

        Returns:
            float: Valor actual del RSI en escala de 0 a 100.
        """
        delta = close.diff().dropna()
        if delta.empty:
            return 50.0
        gain = float(delta.clip(lower=0).ewm(alpha=1 / periodo, adjust=False).mean().iloc[-1])
        loss = float((-delta.clip(upper=0)).ewm(alpha=1 / periodo, adjust=False).mean().iloc[-1])
        if loss == 0.0:
            return 100.0 if gain > 0.0 else 50.0
        return float(100.0 - (100.0 / (1.0 + (gain / loss))))

    def _calcular_adx(
        self,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        periodo: int = 14
    ) -> tuple[float, float, float]:
        """
        Calcula el Average Directional Index (ADX), +DI y -DI de Wilder para cuantificar
        la fuerza de la tendencia (sin importar dirección) y el dominio comprador/vendedor.

        Args:
            high (pd.Series): Precios máximos diarios.
            low (pd.Series): Precios mínimos diarios.
            close (pd.Series): Precios de cierre diarios.
            periodo (int, optional): Periodo de suavizado de Wilder. Por defecto es 14.

        Returns:
            tuple[float, float, float]: Valores actuales de (ADX, +DI, -DI).
        """
        up_move = high.diff()
        down_move = -low.diff()

        # Movimientos direccionales positivos (+DM) y negativos (-DM)
        plus_dm = pd.Series(
            np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
            index=close.index
        )
        minus_dm = pd.Series(
            np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
            index=close.index
        )

        # True Range y suavizado exponencial de Wilder
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)

        atr_s = tr.ewm(alpha=1 / periodo, adjust=False).mean().replace(0.0, np.nan)
        plus_di = (100 * (plus_dm.ewm(alpha=1 / periodo, adjust=False).mean() / atr_s)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        minus_di = (100 * (minus_dm.ewm(alpha=1 / periodo, adjust=False).mean() / atr_s)).replace([np.inf, -np.inf], 0.0).fillna(0.0)

        # Índice direccional (DX) y su media suavizada (ADX)
        denom_di = (plus_di + minus_di).replace(0.0, np.nan)
        dx = (100 * (plus_di - minus_di).abs() / denom_di).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        adx = dx.ewm(alpha=1 / periodo, adjust=False).mean().fillna(0.0)

        return float(adx.iloc[-1]), float(plus_di.iloc[-1]), float(minus_di.iloc[-1])

    def generar_cuadros_decision(
        self,
        precios_close: pd.DataFrame,
        precios_high: pd.DataFrame,
        precios_low: pd.DataFrame,
        spy_close: pd.Series,
        pesos_framework: pd.Series,
        precios_volume: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Evalúa el filtro macroeconómico del mercado (SPY > SMA200), los 9 indicadores
        técnicos y las 6 estrategias de entrada para cada activo del portafolio.

        Args:
            precios_close (pd.DataFrame): Precios de cierre diarios por ticker.
            precios_high (pd.DataFrame): Precios máximos diarios por ticker.
            precios_low (pd.DataFrame): Precios mínimos diarios por ticker.
            spy_close (pd.Series): Precios de cierre diarios del benchmark (SPY).
            pesos_framework (pd.Series): Ponderaciones asignadas por el optimizador.
            precios_volume (pd.DataFrame | None, optional): Volumen diario negociado.
                Si se provee, calcula OBV real; si es None, usa fuerza relativa en rango 20D.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame]:
                - cuadro_indicadores: 9 indicadores técnicos + Veredicto explícito de compra.
                - cuadro_estrategias: Consenso de 6 estrategias de trading + Stop-Loss (2 ATR).
        """
        # Filtro de régimen general de mercado (SPY frente a su media de 200 sesiones)
        spy_clean = spy_close.dropna()
        if spy_clean.empty:
            raise ValueError("La serie del benchmark (SPY) no contiene precios válidos.")

        spy_actual = float(spy_clean.iloc[-1])
        spy_sma200 = float(spy_clean.rolling(200, min_periods=1).mean().iloc[-1])
        mercado_alcista = spy_actual > spy_sma200
        lookback_spy = min(63, len(spy_clean) - 1)
        ret_spy_3m = (
            float(spy_clean.iloc[-1] / spy_clean.iloc[-1 - lookback_spy] - 1)
            if lookback_spy > 0 and float(spy_clean.iloc[-1 - lookback_spy]) > 0
            else 0.0
        )

        filas_indicadores = []
        filas_estrategias = []

        for ticker in pesos_framework.index:
            if (
                ticker not in precios_close.columns
                or ticker not in precios_high.columns
                or ticker not in precios_low.columns
            ):
                continue

            ohlc_t = pd.concat([
                precios_close[ticker].rename('close'),
                precios_high[ticker].rename('high'),
                precios_low[ticker].rename('low'),
            ], axis=1).dropna()
            if len(ohlc_t) < 2:
                continue

            close = ohlc_t['close']
            high = ohlc_t['high']
            low = ohlc_t['low']

            precio = float(close.iloc[-1])
            peso_obj = float(pesos_framework[ticker])

            # --- 1. FAMILIA DE TENDENCIA (Medias Móviles y ADX) ---
            ema_21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
            sma_20_s = close.rolling(20, min_periods=1).mean()
            sma_50_s = close.rolling(50, min_periods=1).mean()
            sma_20 = float(sma_20_s.iloc[-1])
            sma_50 = float(sma_50_s.iloc[-1])
            sma_200 = float(close.rolling(200, min_periods=1).mean().iloc[-1])
            adx_14, plus_di, minus_di = self._calcular_adx(high, low, close, 14)

            # --- 2. FAMILIA DE MOMENTUM (RSI, MACD y Fuerza Relativa 3M vs. SPY) ---
            rsi_14 = self._calcular_rsi(close, 14)
            ema_12 = close.ewm(span=12, adjust=False).mean()
            ema_26 = close.ewm(span=26, adjust=False).mean()
            macd_line = ema_12 - ema_26
            signal_line = macd_line.ewm(span=9, adjust=False).mean()
            macd_hist = float((macd_line - signal_line).iloc[-1])

            lookback_t = min(63, len(close) - 1)
            ret_3m = (
                float(close.iloc[-1] / close.iloc[-1 - lookback_t] - 1)
                if lookback_t > 0 and float(close.iloc[-1 - lookback_t]) > 0
                else 0.0
            )
            rs_spy = ret_3m - ret_spy_3m

            # --- 3. FAMILIA DE VOLATILIDAD (ATR y Bandas de Bollinger %B) ---
            atr_14 = self._calcular_atr(high, low, close, 14)
            std_20_val = close.rolling(20, min_periods=2).std().iloc[-1]
            std_20 = float(std_20_val) if pd.notna(std_20_val) else 0.0
            bb_upper = sma_20 + 2 * std_20
            bb_lower = sma_20 - 2 * std_20
            bb_pct_b = (precio - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) > 0 else 0.5

            # --- 4. FAMILIA DE FLUJO / VOLUMEN (OBV real o proxy de cierre en rango 20D) ---
            if precios_volume is not None and ticker in precios_volume.columns:
                vol = precios_volume[ticker].reindex(close.index).fillna(0)
                obv = (np.sign(close.diff()).fillna(0) * vol).cumsum()
                flujo_positivo = float(obv.iloc[-1]) > float(obv.rolling(20, min_periods=1).mean().iloc[-1])
                etiqueta_flujo = "Acumulación (+)" if flujo_positivo else "Distribución (-)"
            else:
                # Proxy institucional sin volumen: posición del cierre dentro del rango de 20 días
                rango_20 = float(high.iloc[-20:].max() - low.iloc[-20:].min())
                pos_rango = (precio - float(low.iloc[-20:].min())) / rango_20 if rango_20 > 0 else 0.5
                flujo_positivo = pos_rango > 0.60
                etiqueta_flujo = f"Fuerza Rango ({pos_rango:.0%})"

            # =================================================================
            # VEREDICTO JERÁRQUICO DE CONVENIENCIA DE COMPRA (CUADRO 1)
            # =================================================================
            if not mercado_alcista:
                mensaje_compra = "NO CONVIENE: Mercado general (SPY) bajista (< SMA200)"
            elif peso_obj < 0.01:
                mensaje_compra = "NO CONVIENE: Peso ~0% en tu modelo de portafolio"
            elif precio < sma_200:
                mensaje_compra = "NO CONVIENE: Activo en tendencia bajista (< SMA200)"
            elif rs_spy < 0:
                mensaje_compra = "NO CONVIENE: Rinde menos que SPY (RS negativa)"
            elif rsi_14 > 72 or bb_pct_b > 1.05:
                mensaje_compra = "ESPERAR: Sobreextendido (RSI > 72 o fuera de Bollinger)"
            elif precio > sma_50 and 45 <= rsi_14 <= 70 and macd_hist > 0 and adx_14 >= 20:
                mensaje_compra = "SÍ CONVIENE COMPRAR: Tendencia sólida, momentum sano y respaldo del modelo"
            else:
                mensaje_compra = "NEUTRAL / OBSERVAR: Faltan confirmaciones técnicas"

            filas_indicadores.append({
                "Ticker": ticker,
                "Peso_Modelo": f"{peso_obj:.1%}",
                "Precio": round(precio, 2),
                "SMA_50": round(sma_50, 2),
                "SMA_200": round(sma_200, 2),
                "RSI_14": round(rsi_14, 1),
                "MACD_Hist": round(macd_hist, 2),
                "ADX_14": round(adx_14, 1),
                "BB_%B": f"{bb_pct_b:.0%}",
                "ATR_14": round(atr_14, 2),
                "RS_vs_SPY": f"{rs_spy:+.1%}",
                "Flujo": etiqueta_flujo,
                "Veredicto_Compra": mensaje_compra,
            })

            # =================================================================
            # EVALUACIÓN DE 6 ESTRATEGIAS DE ENTRADA (CUADRO 2)
            # =================================================================
            # E1: Cruce de Medias Móviles de corto/mediano plazo (SMA 20 vs SMA 50)
            sma_20_prev = float(sma_20_s.iloc[-2])
            sma_50_prev = float(sma_50_s.iloc[-2])
            if sma_20_prev <= sma_50_prev and sma_20 > sma_50:
                e1_medias = "ENTRAR (Cruce Dorado)"
                ok_1 = True
            elif sma_20 > sma_50 and precio > sma_20:
                e1_medias = "ALCISTA (SMA20 > SMA50)"
                ok_1 = True
            else:
                e1_medias = "NO (SMA20 < SMA50)"
                ok_1 = False

            # E2: Ruptura de Canal Donchian de 20 sesiones (máximo previo de 20 días)
            prev_highs = high.iloc[-21:-1] if len(high) > 1 else high
            max_20d_prev = float(prev_highs.max())
            if precio > max_20d_prev:
                e2_ruptura = "ENTRAR (Ruptura 20D)"
                ok_2 = True
            elif precio >= max_20d_prev * 0.98:
                e2_ruptura = "CERCA (< 2%)"
                ok_2 = False
            else:
                e2_ruptura = "NO (En rango)"
                ok_2 = False

            # E3: Impulso MACD positivo con filtro anti-sobrecompra RSI (45 a 70)
            if macd_hist > 0 and 45 <= rsi_14 <= 70:
                e3_macd = "ENTRAR (MACD+ / RSI OK)"
                ok_3 = True
            elif macd_hist > 0 and rsi_14 > 70:
                e3_macd = "ESPERAR (Sobrecompra)"
                ok_3 = False
            else:
                e3_macd = "NO (Momentum débil)"
                ok_3 = False

            # E4: Retroceso (Pullback) saludable hacia la EMA 21 dentro de tendencia alcista
            dist_ema21 = (precio - ema_21) / ema_21 if ema_21 > 0 else 0.0
            if precio > sma_50 and -0.015 <= dist_ema21 <= 0.025 and rsi_14 < 65:
                e4_pullback = "ENTRAR (Apoyo en EMA21)"
                ok_4 = True
            else:
                e4_pullback = "NO (Sin apoyo EMA21)"
                ok_4 = False

            # E5: Fuerza Direccional ADX (>= 25 con dominio comprador +DI > -DI)
            if adx_14 >= 25 and plus_di > minus_di:
                e5_adx = f"ENTRAR (Tend. Fuerte {adx_14:.0f})"
                ok_5 = True
            elif adx_14 < 20:
                e5_adx = f"NO (Mercado Lateral {adx_14:.0f})"
                ok_5 = False
            else:
                e5_adx = f"NEUTRAL (ADX {adx_14:.0f})"
                ok_5 = False

            # E6: Expansión en zona alta de Bandas de Bollinger (65%-100%) respaldada por flujo
            if 0.65 <= bb_pct_b <= 1.00 and flujo_positivo:
                e6_bb = "ENTRAR (Banda Sup + Flujo)"
                ok_6 = True
            elif bb_pct_b > 1.00:
                e6_bb = "ESPERAR (Fuera Banda Sup)"
                ok_6 = False
            else:
                e6_bb = "NO (Sin expansión)"
                ok_6 = False

            # Consolidar consenso de estrategias activas (0 a 6)
            total_ok = sum([ok_1, ok_2, ok_3, ok_4, ok_5, ok_6])

            if total_ok >= 4 and "SÍ CONVIENE" in mensaje_compra:
                consenso = f"COMPRA FUERTE ({total_ok}/6 estrategias)"
            elif total_ok >= 3 and "NO CONVIENE" not in mensaje_compra:
                consenso = f"COMPRA MODERADA ({total_ok}/6 estrategias)"
            else:
                consenso = f"NO ENTRAR ({total_ok}/6 estrategias)"

            # Dimensionamiento operativo combinando peso del modelo y presupuesto de riesgo por trade (2 ATR)
            stop_loss = round(max(precio - 2.0 * atr_14, 0.0), 2)
            capital_objetivo = max(peso_obj, 0.0) * self.capital_total
            riesgo_max_usd = self.capital_total * self.riesgo_por_trade
            riesgo_por_accion = max(precio - stop_loss, 0.0)
            if capital_objetivo > 0 and precio > 0 and riesgo_por_accion > 0:
                acciones_por_peso = capital_objetivo / precio
                acciones_por_riesgo = riesgo_max_usd / riesgo_por_accion
                acciones_sugeridas = int(max(0, np.floor(min(acciones_por_peso, acciones_por_riesgo))))
            else:
                acciones_sugeridas = 0

            filas_estrategias.append({
                "Ticker": ticker,
                "E1_Cruce_Medias": e1_medias,
                "E2_Ruptura_20D": e2_ruptura,
                "E3_MACD_RSI": e3_macd,
                "E4_Pullback_EMA21": e4_pullback,
                "E5_Fuerza_ADX": e5_adx,
                "E6_Bollinger_Flujo": e6_bb,
                "Stop_Loss_2ATR": stop_loss,
                "Capital_Obj ($)": round(capital_objetivo, 2),
                "Acciones_Sugeridas": acciones_sugeridas,
                "Consenso_Final": consenso,
            })

        return pd.DataFrame(filas_indicadores), pd.DataFrame(filas_estrategias)

    def graficar_tablero_decision(
        self,
        cuadro_indicadores: pd.DataFrame,
        cuadro_estrategias: pd.DataFrame,
        pesos_modelo: pd.Series,
        nombre_modelo: str,
        output_dir: str = 'outputs'
    ) -> str | None:
        """
        Genera un tablero visual ejecutivo de 2 paneles por modelo de optimización
        en `outputs/tableros_decision/tablero_decision_<modelo>.png`:
        - Panel Izquierdo: Gráfico de burbujas que cruza el Score Técnico Integral
          (0 a 10, combinando salud de indicadores y estrategias) contra el Capital
          Objetivo ($ USD) asignado por el optimizador.
        - Panel Derecho: Matriz tipo semáforo (heatmap) con el estado individual de
          los 8 indicadores técnicos principales por activo.

        Args:
            cuadro_indicadores (pd.DataFrame): Tabla 1 devuelta por `generar_cuadros_decision()`.
            cuadro_estrategias (pd.DataFrame): Tabla 2 devuelta por `generar_cuadros_decision()`.
            pesos_modelo (pd.Series): Ponderaciones del modelo evaluado.
            nombre_modelo (str): Etiqueta del modelo (ej. 'Black_Litterman', 'Risk_Parity').
            output_dir (str, optional): Directorio raíz de salida. Por defecto es 'outputs'.

        Returns:
            str | None: Ruta del archivo PNG guardado, o None si no hay datos para graficar.
        """
        if cuadro_indicadores is None or cuadro_indicadores.empty or cuadro_estrategias is None or cuadro_estrategias.empty:
            return None

        carpeta_tableros = os.path.join(output_dir, 'tableros_decision')
        os.makedirs(carpeta_tableros, exist_ok=True)

        # Unir cuadros técnicos y asignar capital teórico según el peso del modelo
        df_merge = pd.merge(cuadro_indicadores, cuadro_estrategias, on='Ticker')
        if df_merge.empty:
            return None
        df_merge['Capital_USD'] = df_merge['Ticker'].map(
            lambda t: float(pesos_modelo.get(t, 0.0)) * self.capital_total
        )
        # Ordenar ascendentemente para que los activos con mayor capital queden arriba en el heatmap
        df_merge = df_merge.sort_values('Capital_USD', ascending=True).reset_index(drop=True)

        scores_integrales = []
        matriz_estados = []
        matriz_textos = []

        for _, r in df_merge.iterrows():
            # 1. Codificar cada indicador técnico en semáforo: 1 (Verde), 0 (Amarillo), -1 (Rojo)
            est_sma50 = 1 if r['Precio'] > r['SMA_50'] else -1
            est_sma200 = 1 if r['Precio'] > r['SMA_200'] else -1

            rsi = r['RSI_14']
            est_rsi = 1 if (45 <= rsi <= 70) else (0 if rsi > 70 else -1)

            est_macd = 1 if r['MACD_Hist'] > 0 else -1

            adx = r['ADX_14']
            est_adx = 1 if adx >= 25 else (0 if adx >= 20 else -1)

            bb_val = float(str(r['BB_%B']).replace('%', '')) / 100.0
            est_bb = 1 if (0.50 <= bb_val <= 1.00) else (0 if bb_val > 1.00 else -1)

            rs_val = float(str(r['RS_vs_SPY']).replace('%', '').replace('+', ''))
            est_rs = 1 if rs_val > 0 else -1

            flujo_str = str(r['Flujo'])
            m_pct = re.search(r"(-?\d+(?:\.\d+)?)%", flujo_str)
            est_flujo = 1 if ('Acumulación' in flujo_str or (m_pct is not None and float(m_pct.group(1)) > 60.0)) else -1

            # Extraer número de estrategias activas del Cuadro 2 (0 a 6)
            est_ok = int(r['Consenso_Final'].split('(')[1].split('/')[0])

            # 2. Calcular Score Técnico Integral (0 a 10): 50% indicadores + 50% estrategias
            puntos_ind = sum(
                1 for e in [est_sma50, est_sma200, est_rsi, est_macd, est_adx, est_bb, est_rs, est_flujo]
                if e == 1
            )
            score_10 = round((puntos_ind / 8.0) * 5.0 + (est_ok / 6.0) * 5.0, 1)
            scores_integrales.append(score_10)

            matriz_estados.append([est_sma50, est_sma200, est_rsi, est_macd, est_adx, est_bb, est_rs, est_flujo])
            matriz_textos.append([
                'OK' if est_sma50 == 1 else 'NO',
                'OK' if est_sma200 == 1 else 'NO',
                f"{rsi:.0f}",
                f"{r['MACD_Hist']:+.1f}",
                f"{adx:.0f}",
                r['BB_%B'],
                r['RS_vs_SPY'],
                '+' if est_flujo == 1 else '-'
            ])

        df_merge['Score_Integral'] = scores_integrales

        # --- CONSTRUCCIÓN DE LA FIGURA DOBLE ---
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(16, 6.8), gridspec_kw={'width_ratios': [1.15, 1.0]}
        )

        # PANEL IZQUIERDO: BURBUJAS (SCORE INTEGRAL VS. CAPITAL $)
        colores = []
        for consenso in df_merge['Consenso_Final']:
            if 'COMPRA FUERTE' in consenso:
                colores.append('#2ca02c')
            elif 'COMPRA MODERADA' in consenso:
                colores.append('#ff7f0e')
            else:
                colores.append('#7f7f7f')

        tamanos = [
            max(140, (abs(c) / self.capital_total) * 2600) if self.capital_total > 0 else 140
            for c in df_merge['Capital_USD']
        ]
        ax1.scatter(
            df_merge['Score_Integral'], df_merge['Capital_USD'],
            s=tamanos, c=colores, edgecolors='black', linewidths=1.2, alpha=0.85, zorder=4
        )
        ax1.axvline(6.0, color='#d62728', linestyle='--', linewidth=1.4)

        for _, row in df_merge.iterrows():
            ax1.annotate(
                f"{row['Ticker']} (${row['Capital_USD']:,.0f})",
                (row['Score_Integral'], row['Capital_USD']),
                xytext=(0, 9), textcoords='offset points',
                ha='center', fontsize=8.5, fontweight='bold'
            )

        leyenda = [
            Line2D([0], [0], marker='o', color='w', label='Compra Fuerte', markerfacecolor='#2ca02c',
                   markeredgecolor='black', markersize=9),
            Line2D([0], [0], marker='o', color='w', label='Compra Moderada', markerfacecolor='#ff7f0e',
                   markeredgecolor='black', markersize=9),
            Line2D([0], [0], marker='o', color='w', label='No Entrar / Esperar', markerfacecolor='#7f7f7f',
                   markeredgecolor='black', markersize=9),
            Line2D([0], [0], color='#d62728', linestyle='--', linewidth=1.4, label='Umbral Técnico (6.0 / 10)')
        ]
        ax1.set_xlim(-0.5, 10.6)
        ax1.set_xticks(range(0, 11))
        cap_min = float(df_merge['Capital_USD'].min())
        cap_max = float(df_merge['Capital_USD'].max())
        y_inf = min(-self.capital_total * 0.04, cap_min * 1.22)
        y_sup = max(cap_max * 1.22, self.capital_total * 0.15)
        ax1.set_ylim(y_inf, y_sup)
        if cap_min < 0:
            ax1.axhline(0, color='#555555', linestyle=':', linewidth=1.0)
        ax1.yaxis.set_major_formatter('${x:,.0f}')
        ax1.set_xlabel('Score Técnico Integral (Indicadores + Estrategias, 0 a 10)')
        ax1.set_ylabel('Capital Objetivo Asignado ($ USD)')
        ax1.set_title('Asignación de Capital vs. Confluencia Integral')
        ax1.legend(handles=leyenda, loc='upper left', fontsize=8)
        ax1.grid(alpha=0.3)

        # PANEL DERECHO: HEATMAP DE LOS 8 INDICADORES DEL CUADRO 1
        datos_hm = np.array(matriz_estados)
        cmap_semaforo = ListedColormap(['#f4a582', '#fee08b', '#a6d96a'])  # Rojo (-1), Amarillo (0), Verde (+1)
        ax2.imshow(datos_hm, cmap=cmap_semaforo, vmin=-1, vmax=1, aspect='auto')

        columnas_ind = ['>SMA50', '>SMA200', 'RSI', 'MACD', 'ADX', 'BB %B', 'RS SPY', 'Flujo']
        ax2.set_xticks(range(len(columnas_ind)))
        ax2.set_xticklabels(columnas_ind, fontsize=9, fontweight='bold')
        ax2.set_yticks(range(len(df_merge)))
        ax2.set_yticklabels(df_merge['Ticker'], fontsize=9.5, fontweight='bold')

        for i in range(len(df_merge)):
            for j in range(len(columnas_ind)):
                ax2.text(
                    j, i, matriz_textos[i][j],
                    ha='center', va='center', color='black', fontsize=8.5, fontweight='bold'
                )

        # Líneas divisorias blancas entre celdas del heatmap
        ax2.set_xticks(np.arange(-0.5, len(columnas_ind), 1), minor=True)
        ax2.set_yticks(np.arange(-0.5, len(df_merge), 1), minor=True)
        ax2.grid(which='minor', color='white', linestyle='-', linewidth=2)
        ax2.tick_params(which='minor', bottom=False, left=False)
        ax2.set_title('Diagnóstico Detallado de Indicadores Técnicos')

        fig.suptitle(
            f'Tablero Táctico Completo — Modelo: {nombre_modelo} (Capital Base: ${self.capital_total:,.0f})',
            fontsize=13, fontweight='bold'
        )
        fig.tight_layout()
        nombre_archivo = f"tablero_decision_{nombre_modelo.lower().replace(' ', '_')}.png"
        ruta_salida = os.path.join(carpeta_tableros, nombre_archivo)
        fig.savefig(ruta_salida, dpi=300)
        plt.close(fig)
        return ruta_salida