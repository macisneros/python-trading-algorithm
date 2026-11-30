import numpy as np
import pandas as pd
import yfinance as yf

class DataHandler:
    def __init__(self, tickers: list[str], benchmark: str, start_date: str):
        self.tickers = tickers
        self.benchmark = benchmark
        self.start_date = start_date
        self.precios = pd.DataFrame()
        self.precio_benchmark = pd.Series(dtype=float)

    def descargar_datos(self) -> None:
        todos = self.tickers + [self.benchmark]
        raw = yf.download(
            todos,
            start=self.start_date,
            auto_adjust=True,
            progress=False,
            threads=False  # <-- Evita el Segmentation Fault en macOS / Python 3.15
        )['Close']
        raw = raw.dropna()
        self.precios = raw[self.tickers]
        self.precio_benchmark = raw[self.benchmark]

    def obtener_retornos_diarios(self) -> tuple[pd.DataFrame, pd.Series]:
        if self.precios.empty:
            self.descargar_datos()
        y_diario = self.precios.pct_change().dropna()
        bench_diario = self.precio_benchmark.pct_change().dropna()
        return y_diario, bench_diario

    def obtener_retornos_mensuales(self) -> pd.DataFrame:
        if self.precios.empty:
            self.descargar_datos()
        return self.precios.resample('ME').last().pct_change().dropna()

    def obtener_datos_fundamentales(self) -> pd.DataFrame:
        """
        Descarga las partidas contables más recientes (Balance General, Estado de Resultados
        y Market Cap) para calcular el Altman Z-Score de cada acción individual.
        """
        registros = []
        for ticker in self.tickers:
            try:
                tk = yf.Ticker(ticker)
                bs = tk.balance_sheet
                inc = tk.income_stmt
                mkt_cap = tk.fast_info.get('marketCap', np.nan)

                if bs.empty or inc.empty:
                    continue

                # Tomamos la columna más reciente (último reporte anual disponible)
                bs_rec = bs.iloc[:, 0]
                inc_rec = inc.iloc[:, 0]

                def _extraer(serie, posibles_claves):
                    for clave in posibles_claves:
                        if clave in serie.index and pd.notna(serie[clave]):
                            return float(serie[clave])
                    return np.nan

                activos_totales = _extraer(bs_rec, ['Total Assets'])
                activos_corr = _extraer(bs_rec, ['Current Assets', 'Total Current Assets'])
                pasivos_corr = _extraer(bs_rec, ['Current Liabilities', 'Total Current Liabilities'])
                pasivos_totales = _extraer(bs_rec, ['Total Liabilities Net Minority Interest', 'Total Liabilities'])
                utilidades_retenidas = _extraer(bs_rec, ['Retained Earnings'])
                ebit = _extraer(inc_rec, ['EBIT', 'Operating Income'])
                ventas = _extraer(inc_rec, ['Total Revenue', 'Operating Revenue'])

                # Capital de trabajo = Activos Corrientes - Pasivos Corrientes
                working_capital = (
                    _extraer(bs_rec, ['Working Capital'])
                    if pd.notna(_extraer(bs_rec, ['Working Capital']))
                    else (activos_corr - pasivos_corr)
                )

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

        return pd.DataFrame(registros).set_index('Ticker')
