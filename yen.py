"""KopLabs USDJPY London VWAP rule, both directions. Dukascopy 1-minute bid candles."""
import lzma,struct,datetime as dt,concurrent.futures as cf,urllib.request,time,os
import pandas as pd,numpy as np
os.makedirs('out',exist_ok=True); L=open('out/yen.txt','w')
def p(*a): s=' '.join(map(str,a)); print(s,flush=True); L.write(s+'\n'); L.flush()
def day(sym,d,div):
    u=f'https://datafeed.dukascopy.com/datafeed/{sym}/{d.year}/{d.month-1:02d}/{d.day:02d}/BID_candles_min_1.bi5'
    for k in range(4):
        try:
            b=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'research-backtest/1.0'}),timeout=30).read()
            if not b: return None
            r=lzma.decompress(b); a=np.array([struct.unpack('>IIIIIf',r[i:i+24]) for i in range(0,len(r),24)])
            a=a[a[:,5]>0]; t=pd.Timestamp(d,tz='UTC')+pd.to_timedelta(a[:,0],unit='s')
            return pd.DataFrame({'o':a[:,1]/div,'c':a[:,2]/div,'l':a[:,3]/div,'h':a[:,4]/div},index=t)
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            time.sleep(3*(k+1))
        except Exception: time.sleep(3*(k+1))
    return 'fail'
def load(sym,div):
    D=[d for d in pd.date_range('2017-11-15','2026-12-21').date if d.weekday()<5]
    t0=time.time(); R=[]
    with cf.ThreadPoolExecutor(6) as ex:
        for i,x in enumerate(ex.map(lambda d:day(sym,d,div),D)):
            R.append(x)
            if i%100==0: p(sym,i,'of',len(D),round(time.time()-t0),'s, fails',sum(isinstance(y,str) for y in R))
    f=sum(isinstance(x,str) for x in R); X=pd.concat([x for x in R if isinstance(x,pd.DataFrame) and len(x)]).sort_index(); p(sym,'days',len(D),'failed',f,'bars',len(X)); return X
def run(X,cost,shift=0,late=0):
    X=X.copy(); X.index=X.index.tz_convert('Europe/London'); out=[]; rng=[]
    for d,g in X.groupby(X.index.date):
        if len(g)<600: continue
        atr=np.mean(rng[-20:]) if len(rng)>=20 else None; pc=run.pc if rng else g.c.iloc[0]
        rng.append(max(g.h.max(),pc)-min(g.l.min(),pc)); run.pc=g.c.iloc[-1]
        if atr is None: continue
        m=g.index.hour*60+g.index.minute-shift; s=g[(m>=420)&(m<960)]; ms=m[(m>=420)&(m<960)]
        if len(s)<200: continue
        tp=((s.h+s.l+s.c)/3).values; k=np.arange(1,len(tp)+1); av=np.cumsum(tp)/k; sd=np.sqrt(np.maximum(np.cumsum(tp**2)/k-av**2,0)); c=s.c.values
        ok=(ms>=540)&(ms<900)&(sd>0)&(np.abs(c-av)>2.5*sd); w=np.flatnonzero(ok)
        if not len(w) or w[0]+1+late>=len(c): continue
        i=w[0]; dr=1 if c[i]>av[i] else -1; j=i+1+late; e=s.o.values[j]; st=.5*atr; r={}
        for nm,q in (('away',dr),('back',-dr)):
            bad=(s.l.values[j:]<=e-st) if q==1 else (s.h.values[j:]>=e+st); x=np.flatnonzero(bad)
            r[nm]=(-1.0 if len(x) else (c[-1]-e)*q/st)-cost/st
        out.append((pd.Timestamp(d),r['away'],r['back']))
    return pd.DataFrame(out,columns=['d','away','back']).set_index('d')
def show(T,nm):
    for k in ('away','back'):
        x=T[k]; q=x.cumsum(); y=x.groupby(x.index.year).sum()
        p(f"{nm:28s} {k}: {len(x)} trades, win {(x>0).mean()*100:.0f}%, avg {x.mean():+.3f}R, PF {x[x>0].sum()/-x[x<0].sum():.2f}, max DD {(q.cummax()-q).max():.0f}R | "+' '.join(f'{a}:{b:+.0f}' for a,b in y.items()))
U=load('USDJPY',1000.)
B=run(U,.010); show(B,'cost 1.0 pip'); show(run(U,.020),'cost 2.0 pips'); show(run(U,0),'no cost'); show(run(U,.010,late=1),'1 min late'); show(run(U,.010,shift=-420),'Tokyo clock (7h earlier)'); show(run(U,.010,shift=300),'New York clock (5h later)')
x=B.away; n=x[x.index>='2026-10-19']; p('since 19 Oct 2026, away:',len(n),'trades',round(n.sum(),2),'R'); s=x.sort_values(ascending=False); p('total',round(x.sum(),1),'R; without best 20:',round(s[20:].sum(),1),'; without best 50:',round(s[50:].sum(),1))
sd=x.std()/np.sqrt(len(x)); p('t-stat',round(x.mean()/sd,2)); B.to_csv('out/yen_trades.csv')
