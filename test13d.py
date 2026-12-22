"""Buy after an activist's first 13D filing. Data: SEC form index (events.csv), Yahoo daily prices."""
import pandas as pd, numpy as np, yfinance as yf, time, os
H={'20d':20,'3m':63,'12m':252}; COST=0.005
os.makedirs('out',exist_ok=True); LOG=open('out/results.txt','w')
def p(*a):
    s=' '.join(map(str,a)); print(s,flush=True); LOG.write(s+'\n')
def load(tk):
    O={}
    for i in range(0,len(tk),60):
        b=tk[i:i+60]
        for k in range(3):
            try:
                x=yf.download(b,start='2011-01-01',auto_adjust=True,actions=True,progress=False,threads=True,group_by='ticker'); break
            except Exception as e: x=None; time.sleep(20)
        if x is None: continue
        for t in b:
            try: d=x[t][['Open','Close','Volume','Stock Splits']].dropna(subset=['Close'])
            except Exception: continue
            if len(d)>30: O[t]=d
        time.sleep(1.5)
    return O
def boot(x,dates,n=4000):   # resample whole months: events in one month are not independent
    g=[v.values for _,v in x.groupby(dates.dt.to_period('M').values)]; r=np.random.default_rng(1); k=len(g)
    m=[np.concatenate([g[j] for j in r.integers(0,k,k)]).mean() for _ in range(n)]
    return np.percentile(m,[2.5,97.5])
def summary(E,name):
    p(f'\n## {name}: {len(E)} trades')
    if len(E)<20: return
    for h in H:
        x=E.dropna(subset=[h]); 
        if len(x)<20: continue
        e=x[h]-x['iwm_'+h]; s=x[h]-x['spy_'+h]; lo,hi=boot(e,x.date)
        cut=e.sort_values().iloc[:-max(1,int(len(e)*.02))].mean()
        p(f"{h:>4} n={len(x):5d} avg {x[h].mean()*100:6.1f}% med {x[h].median()*100:6.1f}% win {(x[h]>0).mean()*100:3.0f}% | vs small caps {e.mean()*100:5.1f}% (95%: {lo*100:.1f} to {hi*100:.1f}) med {e.median()*100:5.1f}% beat {(e>0).mean()*100:3.0f}% | vs S&P {s.mean()*100:5.1f}% | no top 2%: {cut*100:5.1f}%")
def main():
    ev=pd.read_csv('events.csv',dtype={'date':str}); ev['date']=pd.to_datetime(ev.date)
    p('events',len(ev),'activist',int(ev.act.sum()),ev.date.min().date(),ev.date.max().date())
    nt=ev[ev.ticker.isna()]; p('no current ticker (delisted, bought out, renamed): activist',int(nt.act.sum()),'other',int((nt.act==0).sum()))
    ev=ev.dropna(subset=['ticker'])
    B=load(['SPY','IWM']); D=load(sorted(ev.ticker.unique())); p('tickers with prices',len(D),'of',ev.ticker.nunique())
    cal=B['SPY'].index; rows=[]; why={}
    def skip(k,a): why[(k,a)]=why.get((k,a),0)+1
    for r in ev.itertuples():
        d=D.get(r.ticker)
        if d is None: skip('no price data',r.act); continue
        i=d.index.searchsorted(r.date,side='right')      # first session AFTER the filing date
        if i>=len(d) or (d.index[i]-r.date).days>7: skip('not trading then',r.act); continue
        if i<21: skip('under 21 days of history',r.act); continue
        fut=d['Stock Splits'].iloc[i:]; f=fut[fut>0].prod() if (fut>0).any() else 1.0
        raw=d.Close.iloc[i-1]*f; dv=(d.Close*d.Volume).iloc[i-20:i].mean()
        if not raw>=1: skip('under $1',r.act); continue
        if not dv>=5e5: skip('under $500k a day',r.act); continue
        o=d.Open.iloc[i]
        if not o>0: skip('bad open',r.act); continue
        q=dict(date=r.date,ticker=r.ticker,filer=r.filer,act=r.act,raw=raw,dv=dv,run20=d.Close.iloc[i-1]/d.Close.iloc[i-21]-1,gap=o/d.Close.iloc[i-1]-1)
        for h,n in H.items():
            j=cal.searchsorted(d.index[i])+n
            if j>=len(cal): q[h]=q['spy_'+h]=q['iwm_'+h]=np.nan; continue
            z=d.Close[:cal[j]].iloc[-1]                  # stopped trading earlier: last price
            q[h]=z/o*(1-COST)-1
            for b in ('SPY','IWM'):
                bb=B[b]; q[b.lower()+'_'+h]=bb.Close[cal[j]]/bb.Open[d.index[i]]-1
        if max(q.get('12m') or 0,q.get('20d') or 0)>30: skip('bad price data',r.act); continue
        rows.append(q)
    p('skipped (reason, activist?):',why)
    E=pd.DataFrame(rows).sort_values('date'); E.to_csv('out/trades.csv',index=False)
    A=E[E.act==1]; N=E[E.act==0]
    p('activist: median run-up in the 20 days before',round(A.run20.median()*100,1),'% mean',round(A.run20.mean()*100,1),'%; next-open gap mean',round(A.gap.mean()*100,1),'%')
    summary(A,'ACTIVIST FUNDS, all'); summary(A[A.date<'2019'],'activist 2012-2018'); summary(A[A.date>='2019'],'activist 2019-2026')
    summary(A[A.raw<5],'activist, price under $5'); summary(A[A.raw>=5],'activist, price $5+')
    summary(A[A.dv>=5e6],'activist, over $5M a day'); summary(N,'ALL OTHER 13D FILERS')
    for h in ('12m',):
        x=A.dropna(subset=[h]); e=x[h]-x['iwm_'+h]; p('\nby year, 12m vs small caps:'); p((e.groupby(x.date.dt.year).agg(['size','mean','median'])*[1,100,100]).round(1).to_string())
    connors()
def connors():
    p('\n\n# CONNORS DOUBLE 7s (long only): close > SMA200 and 7-day low close: buy; sell at 7-day high close. 0.04% round trip')
    for t in ('SPY','QQQ','GLD','IWM','DIA','EWJ','SLV'):
        d=yf.download(t,start='2002-01-01',auto_adjust=True,progress=False); d.columns=[c[0] if isinstance(c,tuple) else c for c in d.columns]
        c=d.Close; s=c.rolling(200).mean(); lo=c==c.rolling(7).min(); hi=c==c.rolling(7).max(); T=[]; e=None
        dn=c.diff(); up=dn.clip(lower=0).ewm(alpha=.5,adjust=False).mean(); w=(-dn.clip(upper=0)).ewm(alpha=.5,adjust=False).mean(); rsi=100-100/(1+up/w)
        for i in range(200,len(c)):
            if e is None and c.iloc[i]>s.iloc[i] and lo.iloc[i]: e=i
            elif e is not None and hi.iloc[i]: T.append((c.index[e],c.iloc[i]/c.iloc[e]-1-.0004,i-e,rsi.iloc[e]<10,c.iloc[e:i+1].min()/c.iloc[e]-1)); e=None
        T=pd.DataFrame(T,columns=['d','r','n','r2','mae'])
        for nm,x in (('2003-2008',T[T.d<'2009']),('2009-2017',T[(T.d>='2009')&(T.d<'2018')]),('2018-2022',T[(T.d>='2018')&(T.d<'2023')]),('2023-2026',T[T.d>='2023'])):
            if len(x)<5: continue
            pf=x.r[x.r>0].sum()/max(1e-9,-x.r[x.r<0].sum()); p(f"{t} {nm}: {len(x):3d} trades, win {(x.r>0).mean()*100:3.0f}%, avg {x.r.mean()*100:5.2f}%, PF {pf:4.2f}, worst {x.r.min()*100:5.1f}%, worst open loss {x.mae.min()*100:5.1f}%, hold {x.n.mean():.0f}d, entry also RSI2<10: {x.r2.mean()*100:.0f}%")
if __name__=='__main__': main()
