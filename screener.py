import os
import io
import json
import time
import requests
import pandas as pd
import yfinance as yf
import concurrent.futures
from datetime import datetime, timezone

# Configurazione
SEC_EMAIL = "giampiero@gmail.com"
LIMIT_TICKERS = 50  # Imposta a None per analizzare tutto l'S&P 500
MAX_WORKERS = 2     # Basso per evitare ban IP su GitHub Actions
HURDLE_RATE = 0.10  # Tasso di sconto minimo (10%)

class SECExtractor:
    def __init__(self, email):
        self.headers = {'User-Agent': f'ValueScreener {email}'}
        self.ticker_map = self._load_ticker_map()

    def _load_ticker_map(self):
        try:
            resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=self.headers, timeout=15)
            if resp.status_code == 200:
                return {v['ticker'].upper(): str(v['cik_str']).zfill(10) for v in resp.json().values()}
        except Exception:
            pass
        return {}

    def get_facts(self, ticker):
        cik = self.ticker_map.get(ticker.upper())
        if not cik:
            return None
        try:
            resp = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=self.headers, timeout=15)
            return resp.json() if resp.status_code == 200 else None
        except Exception:
            return None

    def get_metric(self, data, concepts):
        if not data:
            return pd.DataFrame()
        for concept in concepts:
            try:
                units = data['facts']['us-gaap'][concept]['units']
                unit_key = 'USD' if 'USD' in units else list(units.keys())[0]
                df = pd.DataFrame(units[unit_key])
                df = df[df['form'].str.contains('10-K', na=False)].drop_duplicates(subset=['end'], keep='last')
                if not df.empty:
                    return df[['end', 'val']].rename(columns={'end': 'Data', 'val': 'Valore'})
            except KeyError:
                continue
        return pd.DataFrame()

def calcola_dcf(fcf_iniziale, azioni, discount_rate, growth_rate):
    if azioni <= 0 or fcf_iniziale <= 0:
        return 0.0
    fcf_per_share = fcf_iniziale / azioni
    terminal_growth = 0.025
    
    pv_stage1 = 0.0
    fcf_proj = fcf_per_share
    for year in range(1, 6):
        fcf_proj *= (1 + growth_rate)
        pv_stage1 += fcf_proj / ((1 + discount_rate) ** year)
        
    terminal_value = (fcf_proj * (1 + terminal_growth)) / (discount_rate - terminal_growth)
    pv_stage2 = terminal_value / ((1 + discount_rate) ** 5)
    return pv_stage1 + pv_stage2

def calcola_roic(stock, info):
    try:
        fin = stock.financials
        bs = stock.balance_sheet
        if fin.empty or bs.empty:
            return None

        # EBIT
        ebit = None
        for key in ['Operating Income', 'EBIT']:
            if key in fin.index:
                ebit = fin.loc[key].iloc[0]
                break
        if ebit is None or pd.isna(ebit):
            return None

        # Aliquota fiscale effettiva (fallback 21%)
        tax_rate = 0.21
        if 'Tax Provision' in fin.index and 'Pretax Income' in fin.index:
            pretax = fin.loc['Pretax Income'].iloc[0]
            tax = fin.loc['Tax Provision'].iloc[0]
            if pretax and pretax > 0 and not pd.isna(tax):
                tax_rate = max(0.0, min(tax / pretax, 0.35))

        nopat = ebit * (1 - tax_rate)

        # Capitale Investito = Debito Totale + Equity - Cassa
        equity = None
        for key in ['Stockholders Equity', 'Total Stockholder Equity', 'Common Stock Equity']:
            if key in bs.index:
                equity = bs.loc[key].iloc[0]
                break
        if equity is None or pd.isna(equity):
            return None

        total_debt = info.get('totalDebt', 0) or 0
        total_cash = info.get('totalCash', 0) or 0
        invested_capital = total_debt + equity - total_cash

        if invested_capital <= 0:
            return None
        return round((nopat / invested_capital) * 100, 2)
    except Exception:
        return None

def analizza_ticker(ticker, sec):
    try:
        time.sleep(0.6)  # Rate-limit protection
        stock = yf.Ticker(ticker)
        info = stock.info
        if not info:
            return None

        # 1. Filtro Settoriale
        settore = info.get('sector', '')
        if settore in ['Financial Services', 'Real Estate']:
            return None

        # 2. Dati di Mercato
        storia = stock.history(period="1d")
        if storia.empty:
            return None
        prezzo = float(storia['Close'].iloc[-1])
        azioni = info.get('sharesOutstanding')
        if not azioni or azioni <= 0:
            return None

        # 3. Qualità: ROIC >= 12%
        roic = calcola_roic(stock, info)
        if roic is None or roic < 12.0:
            return None

        # 4. Estrazione FCF (SEC con fallback Yahoo)
        ocf_terms = ['NetCashProvidedByUsedInOperatingActivities', 'NetCashProvidedByUsedInOperatingActivitiesContinuingOperations']
        capex_terms = ['PaymentsToAcquirePropertyPlantAndEquipment', 'PaymentsToAcquireProductiveAssets', 'CapitalExpenditures']

        facts = sec.get_facts(ticker)
        ocf = sec.get_metric(facts, ocf_terms)
        capex = sec.get_metric(facts, capex_terms)

        fcf_history = []
        if not ocf.empty and not capex.empty:
            fcf_df = pd.merge(ocf, capex, on='Data', suffixes=('_ocf', '_capex')).sort_values('Data')
            if fcf_df.empty:
                return None
            fcf_df['FCF'] = fcf_df['Valore_ocf'] - fcf_df['Valore_capex'].abs()
            fcf_base = float(fcf_df['FCF'].tail(3).mean())

            # Storico per grafici PWA (ultimi 6 anni)
            for _, row in fcf_df.tail(6).iterrows():
                fcf_history.append({
                    'year': str(row['Data'])[:4],
                    'fcf_m': round(float(row['FCF']) / 1_000_000, 1)
                })

            # CAGR FCF
            try:
                base_fcf = fcf_df.iloc[-4]['FCF'] if len(fcf_df) >= 4 else fcf_df.iloc[0]['FCF']
                last_fcf = fcf_df.iloc[-1]['FCF']
                if base_fcf > 0 and last_fcf > 0:
                    cagr = (last_fcf / base_fcf) ** (1 / min(3, len(fcf_df) - 1)) - 1
                    crescita_base = max(min(cagr, 0.12), -0.05)
                else:
                    crescita_base = 0.05
            except Exception:
                crescita_base = 0.05
        else:
            # Fallback Yahoo Finance
            try:
                cf = stock.cashflow
                fcf_base = float(cf.loc['Operating Cash Flow'].iloc[0]) - abs(float(cf.loc['Capital Expenditure'].iloc[0]))
                crescita_base = 0.05
            except Exception:
                return None

        if fcf_base <= 0:
            return None

        # 5. Solidità: Debito Netto / FCF <= 4.0
        net_debt = (info.get('totalDebt', 0) or 0) - (info.get('totalCash', 0) or 0)
        net_debt_fcf = round(net_debt / fcf_base, 2)
        if net_debt_fcf > 4.0:
            return None

        # 6. DCF Antifragile (Hurdle Rate 10%)
        val_base = calcola_dcf(fcf_base, azioni, HURDLE_RATE, crescita_base)
        val_bear = calcola_dcf(fcf_base, azioni, HURDLE_RATE + 0.015, crescita_base * 0.5)
        val_bull = calcola_dcf(fcf_base, azioni, HURDLE_RATE - 0.01, min(crescita_base * 1.5, 0.15))

        valore_intrinseco = (val_base * 0.50) + (val_bear * 0.25) + (val_bull * 0.25)
        if valore_intrinseco <= 0:
            return None

        mos = round(((valore_intrinseco - prezzo) / valore_intrinseco) * 100, 2)
        if mos <= 0:
            return None

        return {
            'ticker': ticker,
            'name': info.get('shortName', ticker),
            'sector': settore,
            'price': round(prezzo, 2),
            'intrinsic_value': round(valore_intrinseco, 2),
            'margin_of_safety': mos,
            'roic': roic,
            'net_debt_fcf': net_debt_fcf,
            'fcf_history': fcf_history
        }
    except Exception:
        return None

def main():
    print("Avvio scraping S&P 500...")
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    html = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15).text
    tickers = [str(t).replace('.', '-') for t in pd.read_html(io.StringIO(html))[0]['Symbol'].tolist()]

    if LIMIT_TICKERS:
        tickers = tickers[:LIMIT_TICKERS]

    sec = SECExtractor(SEC_EMAIL)
    risultati = []

    print(f"Analisi di {len(tickers)} aziende in corso...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(analizza_ticker, t, sec): t for t in tickers}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            res = future.result()
            if res:
                risultati.append(res)
                print(f"[{i}/{len(tickers)}] PROMOSSA: {res['ticker']} (MoS: {res['margin_of_safety']}%)")

    risultati.sort(key=lambda x: x['margin_of_safety'], reverse=True)

    os.makedirs('data', exist_ok=True)
    output = {
        'last_updated': datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        'total_analyzed': len(tickers),
        'undervalued_count': len(risultati),
        'stocks': risultati
    }

    with open('data/screening.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)

    print(f"Completato. Trovate {len(risultati)} aziende sottovalutate. Salvato in data/screening.json")

if __name__ == "__main__":
    main()
