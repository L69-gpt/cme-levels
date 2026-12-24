from AlgorithmImports import *
import numpy as np
from datetime import timedelta

# Daily GEX levels from NDX index options (NDX + NDXP weeklies), same maths as the CME bot.
# Output: one line per day "YYYY-MM-DD FLIP a b; PUT p; CALL c; POS ..; NEG ..; FUT NASDAQ:NDX"
# Levels are in NDX index points; the OTEX script converts them to the chart with the live NDX gap.
class GexExportNDX(QCAlgorithm):

    def initialize(self):
        y = int(self.get_parameter("year") or 2025)
        self.year = y
        self.set_start_date(y, 1, 1)
        self.set_end_date(min(y, 2026), 12, 31 if y < 2026 else 12)
        self.set_cash(100000)
        self.ndx = self.add_index("NDX", Resolution.DAILY).symbol
        self.opts = []
        for t in ["NDX", "NDXP"]:
            o = self.add_index_option(self.ndx, t, Resolution.DAILY)
            o.set_filter(lambda u: u.strikes(0, 0).expiration(0, 1))   # keep subscriptions tiny
            self.opts.append(o.symbol)
        self.lines = []
        self.shown = False
        self.schedule.on(self.date_rules.every_day(self.ndx), self.time_rules.at(9, 0), self.run)

    def chain_df(self, sym):
        try:
            df = self.option_chain(sym, flatten=True).data_frame
            return df if df is not None and len(df) else None
        except Exception as e:
            self.debug(f"chain err {e}")
            return None

    def run(self):
        frames = [d for d in (self.chain_df(s) for s in self.opts) if d is not None]
        if not frames:
            return
        df = pd.concat(frames)
        if not self.shown:
            self.debug("cols: " + ",".join(map(str, df.columns)))
            self.shown = True
        cols = {c.lower(): c for c in df.columns}
        def col(*names):
            for n in names:
                if n in cols:
                    return df[cols[n]]
            return None
        S = None
        u = col("underlyinglastprice")
        if u is not None and float(u.iloc[0]) > 0:
            S = float(u.iloc[0])
        if not S:
            S = float(self.securities[self.ndx].price)
        if not S or S <= 0:
            return
        K = col("strike").astype(float).values
        right = col("right").values
        is_call = np.array([str(r).lower() in ("0", "call", "optionright.call") for r in right])
        oi = col("openinterest").astype(float).fillna(0).values
        iv = col("impliedvolatility").astype(float).fillna(0).values
        exp = pd.to_datetime(col("expiry").values)
        now = pd.Timestamp(self.time)
        T = np.array([(e - now).total_seconds() for e in exp]) / (365.0 * 86400)
        m = (oi > 0) & (iv > 0.01) & (iv < 3) & (T > 0) & (T <= 1.0)
        K, is_call, oi, iv, T = K[m], is_call[m], oi[m], iv[m], np.maximum(T[m], 1 / 365)
        if len(K) < 20:
            return
        # bot-style: one flat vol per expiry (ATM implied vol), not the per-strike smile
        if self.get_parameter("flatvol") != "0":
            ivf = iv.copy()
            for t in np.unique(T):
                mt = T == t
                j = np.argmin(np.abs(K[mt] - S))
                atm = K[mt][j]
                ivf[mt] = float(np.median(iv[mt][K[mt] == atm]))
            iv = ivf
        W = np.where(is_call, oi, -oi)
        sq = iv * np.sqrt(T)

        def gam(Sx):
            d1 = (np.log(Sx / K) + 0.5 * sq * sq) / sq
            return np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (Sx * sq)

        def tot(Sx):
            return float(np.sum(W * gam(Sx) * 100 * Sx * Sx * 0.01))

        xs = np.linspace(S * 0.97, S * 1.03, 241)
        ys = [tot(x) for x in xs]
        fl = [xs[i] - ys[i] * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
              for i in range(len(xs) - 1) if np.sign(ys[i]) != np.sign(ys[i + 1])]
        flips = sorted(fl, key=lambda q: abs(q - S))[:2]
        k = gam(S) * 100 * S * S * 0.01
        g = pd.DataFrame({"strike": K, "c": np.where(is_call, oi * k, 0.0), "p": np.where(~is_call, -oi * k, 0.0)}).groupby("strike").sum()
        g["net"] = g.c + g.p
        up, dn = g[g.index > S], g[g.index < S]
        call = up.c.idxmax() if len(up) and up.c.max() > 0 else g.c.idxmax()
        put = dn.p.idxmin() if len(dn) and dn.p.min() < 0 else g.p.idxmin()
        used = {call, put}
        pos = [x for x in g.sort_values("net", ascending=False).index if x not in used and g.loc[x, "net"] > 0][:3]
        used |= set(pos)
        neg = [x for x in g.sort_values("net").index if x not in used and g.loc[x, "net"] < 0][:3]
        f = lambda v: f"{v:.2f}"
        parts = []
        if flips:
            parts.append("FLIP " + " ".join(f(x) for x in flips))
        parts += ["PUT " + f(put), "CALL " + f(call)]
        if pos:
            parts.append("POS " + " ".join(f(x) for x in pos))
        if neg:
            parts.append("NEG " + " ".join(f(x) for x in neg))
        parts.append("REG " + ("+" if tot(S) > 0 else "-"))
        parts.append("FUT NASDAQ:NDX")
        line = f"{self.time:%Y-%m-%d} " + "; ".join(parts)
        self.lines.append(line)
        if flips:
            self.plot("GEX", "Flip", float(flips[0]))
        self.plot("GEX", "Put", float(put))
        self.plot("GEX", "Call", float(call))
        self.plot("GEX", "Reg", 1 if tot(S) > 0 else -1)
        if pos:
            self.plot("GEX", "Pos", float(pos[0]))
        if neg:
            self.plot("GEX", "Neg", float(neg[0]))

    def on_end_of_algorithm(self):
        self.debug(f"saved {len(self.lines)} days")
