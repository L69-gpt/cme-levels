"""Backtest of the monthly invest bot, 2006 -> today. Runs on GitHub Actions (needs internet).

Part A  ETF sleeve: the bot's regime + top-3 momentum rules on long-history US ETFs
        (SPY, QQQ, EEM, IWM, GLD, TLT, BIL; the UCITS ETFs in the live bot track the same indexes).
Part B  Stock sleeve: SEC Form 4 open-market purchases via OpenInsider's screener (SEC blocks GitHub's servers).
        Each month: companies where 2+ insiders bought $25k+ total in the last 60 days (by filing
        date, so no look-ahead), price >= $1, $300k+/day traded. Top 5 by $ bought. Hold 12 months.
Part C  Whole bot: $500 a month for every month, split like the bot (40%/20% stocks), vs
        putting the same $500 a month into a world index (VT, SPY before 2008).
Limits it can't fix: no point-in-time P/B, FCF or share-count history for free, so the
value/safety score and dilution filter are NOT in the test (insider + price + liquidity only).
Stocks with no price history (mostly delisted) are counted as -100% (worst case) and also
reported separately.
"""
import io, os, sys, time, zipfile, urllib.request, datetime as dt
import numpy as np, pandas as pd

UA = {'User-Agent': os.getenv('SEC_UA', 'invest-bot backtest research bot@users.noreply.github.com')}
START = 2006
OUT = 'backtest_out'
ETF_ON = ['SPY', 'QQQ', 'EEM', 'IWM', 'GLD']
ETF_OFF = ['BIL', 'TLT', 'GLD']
BENCH = 'VT'


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


# ---------------------------------------------------------------- SEC insider purchases
def sec_quarter(y, q):
    raw = None
    for host in ('https://www.sec.gov', 'https://dcm.sec.gov'):
        try:
            raw = get(f'{host}/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip', tries=2)
            break
        except Exception as e:
            err = e; print('  ', host, e, flush=True)
    if raw is None:
        raise err
    z = zipfile.ZipFile(io.BytesIO(raw))
    rd = lambda n: pd.read_csv(z.open([f for f in z.namelist() if f.upper().endswith(n)][0]), sep='\t',
                               dtype=str, low_memory=False, on_bad_lines='skip')
    sub = rd('SUBMISSION.TSV')[['ACCESSION_NUMBER', 'FILING_DATE', 'ISSUERTRADINGSYMBOL']]
    own = rd('REPORTINGOWNER.TSV')[['ACCESSION_NUMBER', 'RPTOWNERCIK']]
    tr = rd('NONDERIV_TRANS.TSV')
    tr = tr[tr.TRANS_CODE == 'P'][['ACCESSION_NUMBER', 'TRANS_SHARES', 'TRANS_PRICEPERSHARE']]
    tr['usd'] = pd.to_numeric(tr.TRANS_SHARES, errors='coerce') * pd.to_numeric(tr.TRANS_PRICEPERSHARE, errors='coerce')
    tr = tr.groupby('ACCESSION_NUMBER', as_index=False).usd.sum()
    d = tr.merge(sub, on='ACCESSION_NUMBER').merge(own.drop_duplicates('ACCESSION_NUMBER'), on='ACCESSION_NUMBER')
    d['filed'] = pd.to_datetime(d.FILING_DATE, format='mixed', dayfirst=False, errors='coerce')
    d['ticker'] = d.ISSUERTRADINGSYMBOL.str.upper().str.strip().str.replace('.', '-', regex=False)
    return d[['filed', 'ticker', 'RPTOWNERCIK', 'usd']].dropna()


def load_insider():
    path = f'{OUT}/insider_buys.parquet'
    if os.path.exists(path):
        return pd.read_parquet(path)
    parts, today = [], dt.date.today()
    for y in range(START, today.year + 1):
        for q in range(1, 5):
            if dt.date(y, 3 * q, 1) > today:
                break
            try:
                parts.append(sec_quarter(y, q)); print('SEC', y, q, len(parts[-1]), flush=True)
            except Exception as e:
                print('SEC miss', y, q, e, flush=True)
                if not parts and (y - START) * 4 + q >= 3:
                    raise SystemExit('SEC refuses downloads: stopping early')
            time.sleep(0.5)
    if not parts:
        raise SystemExit('No SEC insider data could be downloaded')
    d = pd.concat(parts, ignore_index=True)
    d = d[(d.usd > 0) & (d.usd < 5e8) & d.ticker.str.fullmatch(r'[A-Z\-]{1,6}')]
    d.to_parquet(path)
    return d


def fetch_oi_year(y):
    """All insider purchases of $25k+ FILED in year y (OpenInsider, paged). Saved to backtest_out/oi/y.csv."""
    import urllib.parse
    os.makedirs(f'{OUT}/oi', exist_ok=True)
    path = f'{OUT}/oi/{y}.csv'
    if os.path.exists(path):
        return
    rows, t0 = [], time.time()
    for per in pd.period_range(f'{y}-01', f'{y}-12', freq='M'):
        if per.start_time > pd.Timestamp.today():
            break
        a, b = per.start_time.strftime('%m/%d/%Y'), per.end_time.strftime('%m/%d/%Y')
        for page in range(1, 20):
            q = dict(fd=-1, fdr=f'{a} - {b}', td=0, xp=1, vl=25, sortcol=0, cnt=1000, page=page)
            try:
                html = get('http://openinsider.com/screener?' + urllib.parse.urlencode(q)).decode('utf-8', 'replace')
                tabs = pd.read_html(io.StringIO(html))
            except Exception as e:
                print('OI miss', per, page, e, flush=True); break
            t = None
            for x in tabs:
                x.columns = [str(c).replace('\xa0', ' ').strip() for c in x.columns]
                if 'Ticker' in x.columns and 'Insider Name' in x.columns:
                    t = x; break
            if t is None or t.empty:
                break
            usd = t['Value'].astype(str).str.replace(r'[^0-9.]', '', regex=True).replace('', '0').astype(float)
            fd = pd.to_datetime(t['Filing Date'], errors='coerce')
            inside = ((fd >= per.start_time) & (fd <= per.end_time + pd.Timedelta(days=1))).mean()
            if inside < 0.9:
                raise SystemExit(f'Date filter ignored: only {inside:.0%} of rows filed in {per} (got {fd.min()} to {fd.max()})')
            rows.append(pd.DataFrame(dict(filed=pd.to_datetime(t['Filing Date'], errors='coerce'),
                                          ticker=t['Ticker'].astype(str).str.strip().str.replace('.', '-', regex=False),
                                          insider=t['Insider Name'].astype(str).str.strip(), usd=usd)))
            print('OI', per, 'page', page, len(t), f'{time.time()-t0:.0f}s', flush=True)
            time.sleep(0.5)
            if len(t) < 1000:
                break
    d = pd.concat(rows, ignore_index=True).dropna() if rows else pd.DataFrame(columns=['filed', 'ticker', 'insider', 'usd'])
    d.to_csv(path, index=False)
    print('saved', path, len(d), 'buys', flush=True)


def openinsider_signals(months):
    """For each month-end m: companies with 2+ DIFFERENT insiders buying $25k+ (total), filed in the
    60 days up to m. Clusters are counted here from every purchase (no look-ahead)."""
    for y in range(months[0].year - 1, months[-1].year + 1):
        fetch_oi_year(y)
    raw = pd.concat([pd.read_csv(f'{OUT}/oi/{y}.csv', parse_dates=['filed'])
                     for y in range(months[0].year - 1, months[-1].year + 1)], ignore_index=True).dropna()
    out = []
    for m in months:
        w = raw[(raw.filed > m - pd.Timedelta(days=60)) & (raw.filed <= m)]
        g = w.groupby('ticker').agg(insiders=('insider', 'nunique'), usd=('usd', 'sum'))
        g = g[(g.insiders >= 2) & (g.usd >= 25_000)]
        out += [(m, t, r.insiders, r.usd) for t, r in g.iterrows()]
    d = pd.DataFrame(out, columns=['month', 'ticker', 'insiders', 'usd'])
    print('cluster signals per month (avg by year):', d.groupby(d.month.dt.year).size().div(12).round(0).to_dict(), flush=True)
    if d.empty:
        raise SystemExit('No cluster signals found')
    return d


def monthly_signals(ins, months):
    rows = []
    for m in months:                                     # m = month end; signals use filings up to m
        w = ins[(ins.filed > m - pd.Timedelta(days=60)) & (ins.filed <= m)]
        g = w.groupby('ticker').agg(insiders=('RPTOWNERCIK', 'nunique'), usd=('usd', 'sum'))
        g = g[(g.insiders >= 2) & (g.usd >= 25_000)]
        for t, r in g.iterrows():
            rows.append((m, t, r.insiders, r.usd))
    return pd.DataFrame(rows, columns=['month', 'ticker', 'insiders', 'usd'])


# ---------------------------------------------------------------- prices
def prices(tickers, interval='1mo', name=None):
    if name and os.path.exists(f'{OUT}/{name}_c.csv.gz'):
        C = pd.read_csv(f'{OUT}/{name}_c.csv.gz', index_col=0, parse_dates=True)
        DV = pd.read_csv(f'{OUT}/{name}_dv.csv.gz', index_col=0, parse_dates=True)
        return C, DV
    C, DV = _prices(tickers, interval)
    if name:
        C.to_csv(f'{OUT}/{name}_c.csv.gz'); DV.to_csv(f'{OUT}/{name}_dv.csv.gz')
    return C, DV


def _prices(tickers, interval='1mo'):
    import yfinance as yf
    tickers = sorted(set(tickers)); out_c, out_dv = [], []
    for i in range(0, len(tickers), 150):
        b = tickers[i:i + 150]
        x = yf.download(b, start=f'{START-1}-01-01', interval=interval, auto_adjust=True, progress=False, threads=True)
        if x.empty:
            continue
        c, v = x['Close'], x['Volume']
        if isinstance(c, pd.Series):
            c, v = c.to_frame(b[0]), v.to_frame(b[0])
        out_c.append(c); out_dv.append(c * v / 21)        # avg $ per day over the month
        print('prices', i + len(b), '/', len(tickers), flush=True)
    C = pd.concat(out_c, axis=1); DV = pd.concat(out_dv, axis=1)
    C.index = C.index.to_period('M').to_timestamp('M'); DV.index = C.index
    return C.groupby(level=0).last(), DV.groupby(level=0).last()


# ---------------------------------------------------------------- rules
def etf_plan(P, m):
    s = P.loc[:m, 'SPY'].dropna()
    reg = 'ON' if s.iloc[-1] > s.tail(10).mean() else 'OFF'
    menu = ETF_ON if reg == 'ON' else ETF_OFF
    sc = {}
    for t in menu:
        x = P.loc[:m, t].dropna()
        if len(x) >= 13 and x.iloc[-1] > x.tail(10).mean() and x.iloc[-1] / x.iloc[-13] > 1:
            sc[t] = x.iloc[-1] / x.iloc[-13] - 1
    pick = sorted(sc, key=sc.get, reverse=True)[:3] or ['BIL']
    return reg, pick


def stock_pick(sig, C, DV, m, n=5):
    s = sig[sig.month == m].copy()
    if s.empty:
        return []
    ok = []
    for _, r in s.sort_values(['insiders', 'usd'], ascending=False).iterrows():
        if r.ticker not in C.columns or m not in C.index or pd.isna(C.at[m, r.ticker]):
            ok.append((r.ticker, 'noprice')); continue
        if C.at[m, r.ticker] < 1 or DV.at[m, r.ticker] < 300_000:
            continue
        ok.append((r.ticker, 'ok'))
        if sum(1 for _, k in ok if k == 'ok') >= n:
            break
    return ok


def fwd(C, t, m, months=12):
    """Total return of t from month m to m+months; None if no price at m."""
    if t not in C or m not in C.index or pd.isna(C.at[m, t]):
        return None
    after = C.loc[C.index > m, t]
    end = after.iloc[:months].dropna()
    if end.empty:
        return -1.0                                        # disappeared: count as total loss
    return end.iloc[-1] / C.at[m, t] - 1


def worst_drop(h):
    """Biggest fall in value per $ invested (strips out the effect of new deposits)."""
    x = h.value / h.invested
    return round((1 - x / x.cummax()).max() * 100, 1)


def simulate(P, C, DV, sig, months, deposit=500.0, stocks_on=True):
    """Monthly deposits. ETF sleeve held and rebalanced to the current pick each month.
    Each month's stock buys are held 12 months, then cash goes back into the ETF sleeve."""
    etf_val, lots, invested, hist, picks_log = 0.0, [], 0.0, [], []
    allP = pd.concat([P, C], axis=1)
    allP = allP.loc[:, ~allP.columns.duplicated()]
    held = ['BIL']
    for i, m in enumerate(months[:-1]):
        nxt = months[i + 1]
        reg, pick = etf_plan(P, m)
        share = (0.40 if reg == 'ON' else 0.20) if stocks_on else 0.0
        chosen = [t for t, k in stock_pick(sig, C, DV, m) if k == 'ok'] if stocks_on else []
        stock_w = min(share, 0.08 * len(chosen)) if chosen else 0.0
        invested += deposit
        etf_val += deposit * (1 - stock_w)
        for t in chosen:
            lots.append(dict(t=t, buy=m, px=C.at[m, t], usd=deposit * stock_w / len(chosen)))
            picks_log.append((m, t))
        # grow ETF sleeve over the month (equal weight of this month's pick)
        r = np.nanmean([P.at[nxt, t] / P.at[m, t] - 1 for t in pick if not pd.isna(P.at[nxt, t]) and not pd.isna(P.at[m, t])])
        etf_val *= 1 + (0 if np.isnan(r) else r)
        # value stock lots; close lots after 12 months
        stock_val, keep = 0.0, []
        for L in lots:
            p = allP.at[nxt, L['t']] if L['t'] in allP and nxt in allP.index else np.nan
            if pd.isna(p):
                after = allP.loc[allP.index > L['buy'], L['t']].dropna() if L['t'] in allP else pd.Series(dtype=float)
                if after.empty or after.index[-1] < nxt:          # delisted: total loss
                    continue
                p = L.get('last', L['px'])
            L['last'] = p
            v = L['usd'] * p / L['px']
            if (nxt.year - L['buy'].year) * 12 + nxt.month - L['buy'].month >= 12:
                etf_val += v
            else:
                keep.append(L); stock_val += v
        lots = keep
        hist.append((nxt, invested, etf_val + stock_val))
    h = pd.DataFrame(hist, columns=['month', 'invested', 'value']).set_index('month')
    return h, picks_log


def bench_dca(P, months, deposit=500.0, t=BENCH):
    v, inv, hist = 0.0, 0.0, []
    for i, m in enumerate(months[:-1]):
        nxt = months[i + 1]
        tk = t if not pd.isna(P.at[m, t]) and not pd.isna(P.at[nxt, t]) else 'SPY'
        inv += deposit; v = (v + deposit) * P.at[nxt, tk] / P.at[m, tk]
        hist.append((nxt, inv, v))
    return pd.DataFrame(hist, columns=['month', 'invested', 'value']).set_index('month')


def irr(h, deposit=500.0):
    """Yearly return on the deposits (money-weighted)."""
    n = len(h); fv = h.value.iloc[-1]
    lo, hi = -0.99, 1.0
    for _ in range(100):
        r = (lo + hi) / 2; mr = (1 + r) ** (1 / 12) - 1
        val = sum(deposit * (1 + mr) ** (n - k) for k in range(n))
        lo, hi = (r, hi) if val < fv else (lo, r)
    return round(r * 100, 2)


def main(dry=False):
    os.makedirs(OUT, exist_ok=True)
    if dry:
        P, C, DV, ins = fake()
    else:
        P, _ = prices(ETF_ON + ETF_OFF + [BENCH], name='etf')
        months = [m for m in P.index if m.year >= START + 1 and not pd.isna(P.at[m, 'SPY'])]
        sig = openinsider_signals(months)
        C, DV = prices(sig.ticker.unique().tolist(), name='stocks')
    if dry:
        months = [m for m in P.index if m.year >= START + 1 and not pd.isna(P.at[m, 'SPY'])]
        sig = monthly_signals(ins, months)
    L = []
    # ---- Part B: each month's top-5 stocks, 12-month return vs SPY
    rows = []
    for m in months:
        for t, k in stock_pick(sig, C, DV, m):
            r = fwd(C, t, m) if k == 'ok' else None
            s = P.loc[P.index > m, 'SPY'].iloc[:12]
            if len(s) < 12:
                continue
            rows.append(dict(month=m, ticker=t, kind=k, r=r, spy=s.iloc[-1] / P.at[m, 'SPY'] - 1))
    B = pd.DataFrame(rows)
    ok = B[B.kind == 'ok']
    L.append('PART B — insider CLUSTER buys (2+ insiders), top 5 a month by # insiders, held 12 months')
    L.append(f"  picks: {len(ok)}   avg 12m return {ok.r.mean()*100:.1f}%   median {ok.r.median()*100:.1f}%   "
             f"S&P 500 same windows {ok.spy.mean()*100:.1f}%")
    L.append(f"  beat the S&P: {(ok.r > ok.spy).mean()*100:.0f}% of picks   lost 50%+: {(ok.r <= -0.5).mean()*100:.0f}%   "
             f"went to zero/delisted: {(ok.r <= -0.999).mean()*100:.1f}%")
    L.append(f"  signals with no price data at all (likely delisted, skipped by the rule): {(B.kind == 'noprice').sum()}")
    yr = ok.assign(y=ok.month.dt.year).groupby('y').apply(lambda g: pd.Series(dict(n=len(g), pick=round(g.r.mean()*100, 1), spy=round(g.spy.mean()*100, 1))))
    L.append('  by year (pick month):\n' + yr.to_string())
    # ---- Part A & C
    etf_only, _ = simulate(P, C, DV, sig, months, stocks_on=False)
    full, plog = simulate(P, C, DV, sig, months, stocks_on=True)
    bench = bench_dca(P, months)
    L.append('\nPART A/C — $500 every month since ' + str(months[0].date()))
    for name, h in (('World index (VT/SPY) buy & hold', bench), ('Bot: ETF sleeve only', etf_only), ('Bot: ETFs + insider stocks', full)):
        L.append(f"  {name:<34} invested ${h.invested.iloc[-1]:>9,.0f}  value ${h.value.iloc[-1]:>10,.0f}  "
                 f"yearly {irr(h):>6}%  worst drop {worst_drop(h)}%")
    # half-split check: first half vs second half of the period
    mid = months[len(months) // 2]
    for name, h in (('index', bench), ('bot', full)):
        a = h[h.index <= mid]; b = h[h.index > mid]
        L.append(f"  {name} growth per $ invested — first half {a.value.iloc[-1]/a.invested.iloc[-1]:.2f}x, whole period {h.value.iloc[-1]/h.invested.iloc[-1]:.2f}x")
    txt = '\n'.join(L)
    print(txt)
    open(f'{OUT}/results.txt', 'w').write(txt + '\n')
    B.to_csv(f'{OUT}/stock_picks.csv', index=False)
    pd.concat({'index': bench.value, 'etf_only': etf_only.value, 'bot': full.value, 'invested': full.invested}, axis=1).to_csv(f'{OUT}/equity.csv')


def fake():
    rng = np.random.default_rng(0)
    idx = pd.date_range('2005-01-31', '2026-11-30', freq='ME')
    P = pd.DataFrame({t: 100 * np.cumprod(1 + rng.normal(0.006, 0.045, len(idx))) for t in ETF_ON + ETF_OFF + [BENCH]}, index=idx)
    P.loc[:'2008-06-30', BENCH] = np.nan
    tick = [f'T{i}' for i in range(300)]
    C = pd.DataFrame({t: 20 * np.cumprod(1 + rng.normal(0.008, 0.12, len(idx))) for t in tick}, index=idx)
    for t in tick[:20]:
        C.loc[idx[rng.integers(30, 200)]:, t] = np.nan                 # delistings
    DV = pd.DataFrame(rng.uniform(1e5, 5e7, C.shape), index=idx, columns=tick)
    n = 20000
    ins = pd.DataFrame(dict(filed=pd.to_datetime('2006-01-01') + pd.to_timedelta(rng.integers(0, 7600, n), 'D'),
                            ticker=rng.choice(tick + ['ZZZ1', 'ZZZ2'], n), RPTOWNERCIK=rng.integers(0, 60, n).astype(str),
                            usd=rng.uniform(5e3, 5e5, n)))
    return P, C, DV, ins


if __name__ == '__main__':
    if '--oi-year' in sys.argv:
        os.makedirs(OUT, exist_ok=True); fetch_oi_year(int(sys.argv[sys.argv.index('--oi-year') + 1]))
    else:
        main(dry='--dry-run' in sys.argv)
