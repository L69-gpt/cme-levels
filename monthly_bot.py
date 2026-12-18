"""Monthly invest bot — splits one monthly deposit across ETFs and stock picks.

It does NOT place orders. It sends you a buy list; you place the orders in IBKR.

Rulebook (all fixed, so it can be tracked honestly):
  1. Market regime: S&P 500 (CSPX.L) above its 10-month average = RISK-ON, else RISK-OFF.
  2. ETF sleeve: from the menu, keep ETFs above their 10-month average, rank by 12-month
     return, buy the top 3. RISK-OFF uses the defensive menu (T-bills, bonds, gold).
  3. Stock sleeve: companies where 2+ insiders bought $25k+ of their own shares in the last
     60 days (OpenInsider). Then hard filters (no tiny/illiquid/diluting/reverse-split names)
     and a score for insider conviction, value and balance-sheet safety. Top 5 scoring 50+/100.
  4. Risk caps: stocks get 40% (RISK-ON) or 20% (RISK-OFF). Max 8% per stock; stocks under
     $5 max 3% each and 10% together. Anything unused goes to the ETF sleeve.
  5. Sell flags (you decide): insiders now selling, shares up 20%+ in a year, reverse split,
     price down 40% from where the bot first picked it.

Run:  python monthly_bot.py                  (live data)
      python monthly_bot.py --dry-run        (fake data, tests the logic only)
Env:  MONTHLY_USD (default 500), TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID (optional)
"""
import argparse, datetime as dt, io, json, math, os, sys, urllib.parse, urllib.request
import numpy as np, pandas as pd

# ------------------------------------------------------------------ settings
# UCITS ETFs on the London Stock Exchange, priced in USD. As a non-US investor these avoid
# US estate tax and cut dividend withholding to 15% (Irish funds) vs 30% on US-listed ETFs.
GROWTH_MENU = {
    'VWRA.L': 'Vanguard FTSE All-World',
    'CSPX.L': 'iShares S&P 500',
    'CNDX.L': 'iShares Nasdaq 100',
    'EIMI.L': 'iShares Emerging Markets IMI',
    'IUSN.DE': 'iShares MSCI World Small Cap',
    'IGLN.L': 'iShares Physical Gold',
}
DEFENSIVE_MENU = {
    'IB01.L': 'iShares US Treasury 0-1yr (cash-like)',
    'IDTL.L': 'iShares US Treasury 20yr+',
    'IGLN.L': 'iShares Physical Gold',
}
REGIME_TICKER = 'CSPX.L'
RULES = dict(
    n_etfs=3, n_stocks=5,
    stock_share_on=0.40, stock_share_off=0.20,
    max_stock=0.08, max_penny=0.03, max_penny_total=0.10,
    min_price=1.0, min_mcap=50e6, min_dollar_vol=300e3,
    max_share_growth=0.20, max_6m_drop=-0.50,
    insider_days=60, min_insiders=2, min_buy_usd=25_000,
    sell_drop=-0.40, min_score=50,
)
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, 'picks_log.csv')
UA = {'User-Agent': 'Mozilla/5.0 (invest-bot; personal research)'}


# ------------------------------------------------------------------ data (live)
def get_url(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode('utf-8', 'replace')


def monthly_closes(tickers):
    import yfinance as yf
    px = yf.download(list(tickers), period='3y', interval='1mo', auto_adjust=True, progress=False)['Close']
    return px.dropna(how='all')


def insider_cluster_buys():
    """OpenInsider screener: purchases, grouped by company, 2+ insiders, $25k+, last N days."""
    q = dict(fd=RULES['insider_days'], xp=1, vl=RULES['min_buy_usd'] // 1000, grp=2,
             nil=RULES['min_insiders'], sortcol=0, cnt=500, page=1)
    html = get_url('http://openinsider.com/screener?' + urllib.parse.urlencode(q))
    t = [x for x in pd.read_html(io.StringIO(html)) if 'Ticker' in x.columns][0]
    t.columns = [str(c).replace('\xa0', ' ').strip() for c in t.columns]
    money = lambda s: float(str(s).replace('$', '').replace(',', '').replace('+', '') or 0)
    out = pd.DataFrame({
        'ticker': t['Ticker'].astype(str).str.strip(),
        'company': t.get('Company Name', ''),
        'insiders': pd.to_numeric(t.get('Ins', 1), errors='coerce').fillna(1),
        'buy_usd': t['Value'].map(money),
        'filed': t.get('Filing Date', ''),
    })
    return out.groupby('ticker', as_index=False).agg(
        company=('company', 'first'), insiders=('insiders', 'max'), buy_usd=('buy_usd', 'sum'), filed=('filed', 'max'))


def insider_selling(ticker):
    """True if 2+ insiders SOLD in the last 60 days (sell flag)."""
    q = dict(s=ticker, fd=60, xs=1, grp=2, nil=2, cnt=10)
    try:
        html = get_url('http://openinsider.com/screener?' + urllib.parse.urlencode(q))
        return any('Ticker' in x.columns and len(x) for x in pd.read_html(io.StringIO(html)))
    except Exception:
        return False


def fundamentals(ticker):
    import yfinance as yf
    tk = yf.Ticker(ticker)
    i = tk.info or {}
    h = tk.history(period='1y', auto_adjust=True)
    f = dict(ticker=ticker, price=i.get('currentPrice') or (h.Close.iloc[-1] if len(h) else np.nan),
             mcap=i.get('marketCap') or np.nan, pb=i.get('priceToBook') or np.nan,
             ev_ebitda=i.get('enterpriseToEbitda') or np.nan, fcf=i.get('freeCashflow') or np.nan,
             cash=i.get('totalCash') or 0, debt=i.get('totalDebt') or 0,
             sector=i.get('sector', ''), name=i.get('shortName', ticker))
    f['dollar_vol'] = float((h.Close * h.Volume).tail(30).mean()) if len(h) else 0
    f['ret_6m'] = float(h.Close.iloc[-1] / h.Close.iloc[-126] - 1) if len(h) > 126 else np.nan
    try:
        sh = tk.get_shares_full(start=(dt.date.today() - dt.timedelta(days=400)).isoformat()).dropna()
        f['share_growth'] = float(sh.iloc[-1] / sh.iloc[0] - 1) if len(sh) > 1 else 0.0
    except Exception:
        f['share_growth'] = 0.0
    sp = tk.splits
    recent = sp[sp.index >= pd.Timestamp.now(tz=sp.index.tz) - pd.Timedelta(days=730)] if len(sp) else sp
    f['reverse_split'] = bool((recent < 1).any()) if len(recent) else False
    return f


# ------------------------------------------------------------------ data (fake, for --dry-run)
def fake_data():
    rng = np.random.default_rng(3)
    idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=36, freq='MS')
    tick = sorted(set(GROWTH_MENU) | set(DEFENSIVE_MENU))
    drift = {t: rng.normal(0.006, 0.01) for t in tick}
    px = pd.DataFrame({t: 100 * np.cumprod(1 + rng.normal(drift[t], 0.04, len(idx))) for t in tick}, index=idx)
    ins = pd.DataFrame(dict(ticker=list('ABCDEFGHIJ'), company=[f'Co {c}' for c in 'ABCDEFGHIJ'],
                            insiders=rng.integers(2, 7, 10), buy_usd=rng.integers(30_000, 3_000_000, 10),
                            filed='2026-12-10'))
    fund = {}
    for k, t in enumerate(ins.ticker):
        fund[t] = dict(ticker=t, name=f'Co {t}', price=[0.6, 2.5, 4.2, 8, 12, 25, 40, 3.1, 15, 60][k],
                       mcap=[30e6, 80e6, 150e6, 400e6, 900e6, 2e9, 5e9, 120e6, 700e6, 9e9][k],
                       pb=rng.uniform(0.4, 4), ev_ebitda=rng.uniform(-5, 25), fcf=rng.normal(5e6, 2e7),
                       cash=rng.uniform(1e6, 1e8), debt=rng.uniform(0, 2e8), sector='Test',
                       dollar_vol=rng.uniform(1e5, 5e7), ret_6m=rng.uniform(-0.6, 0.6),
                       share_growth=[0.0, 0.5, 0.05, 0.0, 0.1, 0.0, 0.02, 0.0, 0.3, 0.0][k],
                       reverse_split=k == 3)
    return px, ins, fund


# ------------------------------------------------------------------ rules
def regime(px):
    s = px[REGIME_TICKER].dropna()
    return 'RISK-ON' if s.iloc[-1] > s.tail(10).mean() else 'RISK-OFF'


def pick_etfs(px, reg):
    menu = GROWTH_MENU if reg == 'RISK-ON' else DEFENSIVE_MENU
    rows = []
    for t in menu:
        s = px[t].dropna() if t in px else pd.Series(dtype=float)
        if len(s) < 13:
            continue
        rows.append(dict(ticker=t, name=menu[t], price=s.iloc[-1], mom12=s.iloc[-1] / s.iloc[-13] - 1,
                         above=s.iloc[-1] > s.tail(10).mean()))
    e = pd.DataFrame(rows)
    good = e[e.above & (e.mom12 > 0)].sort_values('mom12', ascending=False).head(RULES['n_etfs'])
    if good.empty:                                   # nothing trending: park in T-bills
        good = pd.DataFrame([dict(ticker='IB01.L', name=DEFENSIVE_MENU['IB01.L'],
                                  price=px['IB01.L'].dropna().iloc[-1] if 'IB01.L' in px else np.nan,
                                  mom12=np.nan, above=True)])
    return good


def score_stocks(ins, fund):
    rows, rejected = [], []
    for _, r in ins.iterrows():
        f = fund.get(r.ticker)
        if not f:
            continue
        why = []
        if not f['price'] >= RULES['min_price']: why.append('price < $1')
        if not f['mcap'] >= RULES['min_mcap']: why.append('market cap < $50M')
        if not f['dollar_vol'] >= RULES['min_dollar_vol']: why.append('trades < $300k/day')
        if f['share_growth'] > RULES['max_share_growth']: why.append(f"shares +{f['share_growth']:.0%} in a year (dilution)")
        if f['reverse_split']: why.append('reverse split in last 2y')
        if not (f['ret_6m'] >= RULES['max_6m_drop']): why.append('down 50%+ in 6 months')
        if why:
            rejected.append((r.ticker, '; '.join(why))); continue
        # conviction: insider $ relative to company size, and how many insiders
        conv = min(r.buy_usd / f['mcap'] * 1e4, 10) / 10 * 25 + min(r.insiders, 6) / 6 * 15        # 0-40
        val = 0                                                                                       # 0-35
        if 0 < f['pb'] < 1.5: val += 12
        if 0 < f['ev_ebitda'] < 10: val += 12
        if f['fcf'] > 0 and f['fcf'] / f['mcap'] > 0.05: val += 11
        safe = (10 if f['cash'] >= f['debt'] else 0) + (15 if f['fcf'] > 0 else 0)                   # 0-25
        rows.append(dict(ticker=r.ticker, name=f['name'], price=f['price'], mcap=f['mcap'],
                         insiders=int(r.insiders), insider_usd=r.buy_usd, score=round(conv + val + safe, 1),
                         pb=f['pb'], ev_ebitda=f['ev_ebitda'], fcf_yield=f['fcf'] / f['mcap']))
    s = pd.DataFrame(rows)
    if len(s):
        s = s.sort_values('score', ascending=False)
    return s, rejected


def allocate(reg, etfs, stocks, deposit):
    share = RULES['stock_share_on'] if reg == 'RISK-ON' else RULES['stock_share_off']
    top = stocks[stocks.score >= RULES['min_score']].head(RULES['n_stocks']) if len(stocks) else stocks
    w, penny_used = {}, 0.0
    each = share / max(len(top), 1)
    for _, s in top.iterrows():
        cap = RULES['max_penny'] if s.price < 5 else RULES['max_stock']
        x = min(each, cap)
        if s.price < 5:
            x = min(x, RULES['max_penny_total'] - penny_used); penny_used += x
        if x > 0:
            w[s.ticker] = x
    left = 1 - sum(w.values())
    for _, e in etfs.iterrows():
        w[e.ticker] = left / len(etfs)
    price = {**dict(zip(etfs.ticker, etfs.price)), **dict(zip(top.ticker, top.price))}
    names = {**dict(zip(etfs.ticker, etfs.name)), **dict(zip(top.ticker, top.name))}
    orders = []
    for t, x in sorted(w.items(), key=lambda kv: -kv[1]):
        usd = deposit * x
        p = price.get(t, np.nan)
        orders.append(dict(ticker=t, name=names.get(t, t), weight=round(x * 100, 1), usd=round(usd, 2), price=p,
                           shares=round(usd / p, 4) if p and p == p else np.nan,
                           whole_shares=int(usd // p) if p and p == p else 0))
    return pd.DataFrame(orders)


def sell_flags(fund_now, live):
    """Check past stock picks against the sell rules."""
    if not os.path.exists(LOG):
        return []
    log = pd.read_csv(LOG)
    log = log[log.kind == 'stock']
    flags = []
    for t, g in log.groupby('ticker'):
        first = g.iloc[0]
        f = fund_now(t) if live else None
        if f is None:
            continue
        if f['price'] / first.price - 1 <= RULES['sell_drop']:
            flags.append(f"{t}: down {f['price']/first.price-1:.0%} since first pick ({first.date})")
        if f['share_growth'] > RULES['max_share_growth']:
            flags.append(f"{t}: shares +{f['share_growth']:.0%} in a year (dilution)")
        if f['reverse_split']:
            flags.append(f'{t}: reverse split')
        if live and insider_selling(t):
            flags.append(f'{t}: 2+ insiders selling in the last 60 days')
    return flags


# ------------------------------------------------------------------ output
def telegram(text):
    tok, chat = os.getenv('TELEGRAM_BOT_TOKEN'), os.getenv('TELEGRAM_CHAT_ID')
    if not (tok and chat):
        return
    for i in range(0, len(text), 3900):
        data = urllib.parse.urlencode(dict(chat_id=chat, text=text[i:i + 3900])).encode()
        urllib.request.urlopen(f'https://api.telegram.org/bot{tok}/sendMessage', data, timeout=30)


def report(reg, etfs, stocks, rejected, orders, flags, deposit, today):
    L = [f'MONTHLY INVEST PLAN — {today}', f'Deposit: ${deposit:,.0f}   Market: {reg}', '',
         'BUY LIST (place these in IBKR yourself):']
    for _, o in orders.iterrows():
        sh = f"{o.whole_shares} sh" if o.whole_shares else f"{o.shares} sh (fractional)"
        L.append(f"  {o.ticker:<8} {o.weight:>5}%  ${o.usd:>8,.0f}  ~{sh} @ {o.price:,.2f}  {o['name']}")
    spent = sum((o.whole_shares * o.price) if o.whole_shares else (o.usd if o.ticker.isalpha() else 0) for _, o in orders.iterrows())
    L.append(f'  Cash left after whole-share rounding: ${deposit - spent:,.0f} (keep it for next month)')
    picked = stocks[stocks.score >= RULES['min_score']].head(RULES['n_stocks']) if len(stocks) else stocks
    if len(stocks) and not len(picked):
        L += ['', 'No stock scored 50+ this month: the stock money went to the ETFs.']
    if len(picked):
        L += ['', 'WHY THESE STOCKS (insiders bought, cheap, safe):']
        for _, s in picked.iterrows():
            L.append(f"  {s.ticker}: score {s.score}/100 — {s.insiders} insiders bought ${s.insider_usd:,.0f}; "
                     f"P/B {s.pb:.1f}, EV/EBITDA {s.ev_ebitda:.1f}, FCF yield {s.fcf_yield:.1%}")
    if rejected:
        L += ['', f'REJECTED ({len(rejected)}), e.g.:'] + [f'  {t}: {w}' for t, w in rejected[:8]]
    L += ['', 'SELL FLAGS (your call):'] + ([f'  {x}' for x in flags] or ['  none'])
    L += ['', 'Rules-based research, not financial advice. Check each name before buying.']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--deposit', type=float, default=float(os.getenv('MONTHLY_USD', 500)))
    a = ap.parse_args()
    today = dt.date.today().isoformat()

    if a.dry_run:
        px, ins, fund = fake_data()
        fund_now = None
    else:
        px = monthly_closes(set(GROWTH_MENU) | set(DEFENSIVE_MENU))
        ins = insider_cluster_buys()
        fund = {}
        for t in ins.ticker:
            try:
                fund[t] = fundamentals(t)
            except Exception as e:
                print('skip', t, e, file=sys.stderr)
        fund_now = fundamentals

    reg = regime(px)
    etfs = pick_etfs(px, reg)
    stocks, rejected = score_stocks(ins, fund)
    orders = allocate(reg, etfs, stocks, a.deposit)
    flags = sell_flags(fund_now, not a.dry_run)
    text = report(reg, etfs, stocks, rejected, orders, flags, a.deposit, today)
    print(text)

    os.makedirs(os.path.join(HERE, 'reports'), exist_ok=True)
    open(os.path.join(HERE, 'reports', f'{today[:7]}.md'), 'w').write('```\n' + text + '\n```\n')
    if len(stocks):
        stocks.to_csv(os.path.join(HERE, 'reports', f'{today[:7]}_shortlist.csv'), index=False)
    if not a.dry_run:
        lg = orders.assign(date=today, kind=np.where(orders.ticker.isin(etfs.ticker), 'etf', 'stock'))
        lg[['date', 'kind', 'ticker', 'weight', 'usd', 'price']].to_csv(LOG, mode='a', header=not os.path.exists(LOG), index=False)
        telegram(text)


if __name__ == '__main__':
    main()
