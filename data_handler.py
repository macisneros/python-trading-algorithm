"""
Módulo de Ingesta y Preprocesamiento de Datos Financieros (data_handler.py)
--------------------------------------------------------------------------
Gestiona la descarga de series históricas de precios y estados financieros desde
Yahoo Finance, aplicando limpieza de datos faltantes y transformaciones de
frecuencia (retornos diarios, retornos mensuales y partidas contables).
"""

import numpy as np
import pandas as pd
import yfinance as yf


class DataHandler:
    """
    Gestor centralizado de datos de mercado y fundamentales para el universo de inversión.

    Responsabilidades:
    - Descargar precios de cierre ajustados (dividendos y splits) de los activos y el benchmark.
    - Calcular series limpias de retornos porcentuales diarios y mensuales (lazy loading).
    - Extraer las partidas contables más recientes (Balance General, Estado de Resultados
      y Capitalización Bursátil) para el análisis fundamental (Altman Z-Score).
    """

    def __init__(self, tickers: list[str], benchmark: str, start_date: str):
        """
        Inicializa los parámetros de consulta e instancia contenedores vacíos en memoria.

        Args:
            tickers (list[str]): Lista de símbolos bursátiles del universo de inversión.
            benchmark (str): Ticker del índice de referencia (ej. 'SPY').
            start_date (str): Fecha de inicio del historial en formato 'YYYY-MM-DD'.
        """
        self.tickers = tickers
        self.benchmark = benchmark
        self.start_date = start_date
        self.precios = pd.DataFrame()
        self.precio_benchmark = pd.Series(dtype=float)

    def descargar_datos(self) -> None:
        """
        Descarga precios de cierre ajustados desde Yahoo Finance y alinea el calendario
        bursátil eliminando fechas con valores faltantes (NaN).
        """
        # Combinar universo de activos y benchmark sin duplicados en una sola consulta
        tickers_unicos = list(dict.fromkeys(self.tickers))
        todos = list(dict.fromkeys(tickers_unicos + [self.benchmark]))

        data = yf.download(
            todos,
            start=self.start_date,
            auto_adjust=True,
            progress=False,
            threads=False  # <-- Evita el Segmentation Fault en macOS / Python 3.15
        )
        if data is None or data.empty:
            raise ValueError("No se recibieron datos históricos desde Yahoo Finance.")

        if isinstance(data.columns, pd.MultiIndex):
            if 'Close' in data.columns.get_level_values(0):
                raw = data['Close']
            else:
                raw = data.xs('Close', axis=1, level=1)
        elif 'Close' in data.columns:
            raw = data[['Close']].rename(columns={'Close': todos[0]})
        else:
            raw = data

        if isinstance(raw, pd.Series):
            raw = raw.to_frame(name=todos[0])

        # Eliminar columnas completamente vacías antes de alinear el calendario al benchmark
        raw = raw.dropna(axis=1, how='all')
        if self.benchmark not in raw.columns:
            raise ValueError(f"No se encontraron datos históricos para el benchmark '{self.benchmark}'.")

        bench_valid = raw[self.benchmark].dropna()
        raw = raw.loc[bench_valid.index]

        tickers_validos = [t for t in tickers_unicos if t in raw.columns]
        if not tickers_validos:
            raise ValueError("Ninguno de los tickers solicitados contiene datos históricos válidos.")

        # Alinear filas completas sobre los días bursátiles del benchmark
        raw_alineado = raw[list(dict.fromkeys(tickers_validos + [self.benchmark]))].ffill().dropna()
        self.tickers = tickers_validos
        self.precios = raw_alineado[tickers_validos]
        self.precio_benchmark = raw_alineado[self.benchmark]

    def obtener_retornos_diarios(self) -> tuple[pd.DataFrame, pd.Series]:
        """
        Calcula los retornos porcentuales diarios de los activos y del benchmark.
        Si los precios aún no han sido descargados, ejecuta la descarga automáticamente.

        Returns:
            tuple[pd.DataFrame, pd.Series]:
                - y_diario: Retornos diarios de cada activo del universo.
                - bench_diario: Retornos diarios del índice de referencia.
        """
        if self.precios.empty:
            self.descargar_datos()

        # pct_change() calcula la variación diaria; dropna() descarta la primera fila (NaN)
        y_diario = self.precios.pct_change().dropna()
        bench_diario = self.precio_benchmark.pct_change().dropna()
        return y_diario, bench_diario

    def obtener_retornos_mensuales(self) -> pd.DataFrame:
        """
        Remuestrea los precios diarios al cierre de cada mes ('ME' = Month End)
        y calcula los retornos porcentuales mensuales para la optimización de cartera.

        Returns:
            pd.DataFrame: Matriz de retornos mensuales limpios por activo.
        """
        if self.precios.empty:
            self.descargar_datos()

        return self.precios.resample('ME').last().pct_change().dropna()

    def obtener_datos_fundamentales(self) -> pd.DataFrame:
        """
        Descarga las partidas contables más recientes (Balance General, Estado de Resultados
        y Market Cap) para calcular el Altman Z-Score de cada acción individual.

        Returns:
            pd.DataFrame: Tabla indexada por 'Ticker' con las variables financieras requeridas
                (Working_Capital, Total_Assets, Retained_Earnings, EBIT, Market_Cap,
                Total_Liabilities y Revenue).
        """
        registros = []

        for ticker in self.tickers:
            try:
                tk = yf.Ticker(ticker)
                bs = tk.balance_sheet
                inc = tk.income_stmt
                mkt_cap = np.nan
                try:
                    fi = tk.fast_info
                    if fi is not None:
                        mkt_cap = fi.get('marketCap', np.nan)
                        if pd.isna(mkt_cap):
                            mkt_cap = fi.get('market_cap', np.nan)
                except Exception:
                    mkt_cap = np.nan
                if pd.isna(mkt_cap):
                    try:
                        mkt_cap = (tk.info or {}).get('marketCap', np.nan)
                    except Exception:
                        mkt_cap = np.nan

                # Omitir el activo si Yahoo Finance no dispone de estados financieros
                if bs is None or inc is None or bs.empty or inc.empty:
                    continue

                # Seleccionar la primera columna, que corresponde al último reporte anual disponible
                bs_rec = bs.iloc[:, 0]
                inc_rec = inc.iloc[:, 0]

                def _extraer(serie: pd.Series, posibles_claves: list[str]) -> float:
                    """Busca secuencialmente entre posibles nombres de cuentas contables."""
                    for clave in posibles_claves:
                        if clave in serie.index and pd.notna(serie[clave]):
                            return float(serie[clave])
                    return np.nan

                # Extracción de partidas del Balance General y Estado de Resultados
                activos_totales = _extraer(bs_rec, ['Total Assets'])
                activos_corr = _extraer(bs_rec, ['Current Assets', 'Total Current Assets'])
                pasivos_corr = _extraer(bs_rec, ['Current Liabilities', 'Total Current Liabilities'])
                pasivos_totales = _extraer(bs_rec, ['Total Liabilities Net Minority Interest', 'Total Liabilities'])
                utilidades_retenidas = _extraer(bs_rec, ['Retained Earnings'])
                ebit = _extraer(inc_rec, ['EBIT', 'Operating Income'])
                ventas = _extraer(inc_rec, ['Total Revenue', 'Operating Revenue'])

                # Calcular Capital de Trabajo explícitamente si no viene reportado como partida directa
                wc_directo = _extraer(bs_rec, ['Working Capital'])
                working_capital = wc_directo if pd.notna(wc_directo) else (activos_corr - pasivos_corr)

                registros.append({
                    'Ticker': ticker,
                    'Working_Capital': working_capital,
                    'Total_Assets': activos_totales,
                    'Retained_Earnings': utilidades_retenidas,
                    'EBIT': ebit,
                    'Market_Cap': float(mkt_cap) if pd.notna(mkt_cap) else np.nan,
                    'Total_Liabilities': pasivos_totales,
                    'Revenue': ventas
                })
            except Exception as e:
                print(f"Advertencia: No se pudieron extraer fundamentales de {ticker}: {e}")

        if not registros:
            return pd.DataFrame(columns=[
                'Working_Capital', 'Total_Assets', 'Retained_Earnings',
                'EBIT', 'Market_Cap', 'Total_Liabilities', 'Revenue'
            ]).rename_axis('Ticker')

        return pd.DataFrame(registros).set_index('Ticker')