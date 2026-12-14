"""Run in DeepHedging_Real. Only historical observations, no data generation."""
from pathlib import Path
import sqlite3, shutil, subprocess, sys
import pandas as pd
import numpy as np
import zstandard as zstd

ROOT=Path("data")
DB=ROOT/"spy_options.db"
URL="https://media.githubusercontent.com/media/waterscep/sks-options-dataset-hist/main/data/spy_options.db.zst"
OUT=Path("real_sample")
def fetch():
    if DB.exists(): return
    archive=ROOT/"spy_options.db.zst"
    if shutil.disk_usage(ROOT).free < 12_000_000_000:
        raise SystemExit("Need 12 GB free for archive, database and analysis. No files removed.")
    if not archive.exists():
        part=Path(str(archive)+".part")
        subprocess.run(["curl","-fL","--retry","3","-C","-",URL,"-o",str(part)],check=True)
        with part.open("rb") as f:
            if f.read(4)!=b"\x28\xb5\x2f\xfd": raise ValueError("Not a Zstandard archive")
        part.replace(archive)
    print("Decompressing SQLite ...",flush=True)
    tmp=ROOT/"spy_options.db.partial"
    with archive.open('rb') as src,tmp.open('wb') as dst:
        zstd.ZstdDecompressor().copy_stream(src,dst)
    with tmp.open('rb') as f:
        if f.read(16)!=b'SQLite format 3\x00': raise ValueError("Bad SQLite header")
    tmp.replace(DB)

def ident(x):
    return '"'+x.replace('"','""')+'"'

def select(c):
    tables=[t[0] for t in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    cols={t:{u[1].lower() for u in c.execute("PRAGMA table_info("+ident(t)+")")} for t in tables}
    (OUT/'schema.txt').write_text(str(cols))
    print(cols,flush=True)
    name=next(t for t in tables if {'contract_id','expiration','bid','ask','delta','strike','type','date','implied_volatility','gamma'}<=cols[t])
    price=next(t for t in tables if t.lower()=='underlying_prices')
    stock=pd.read_sql_query("SELECT * FROM "+ident(price),c)
    stock.columns=stock.columns.str.lower()
    if 'symbol' in stock: stock=stock[stock.symbol=='SPY']
    stock.to_csv(OUT/'underlying.csv',index=False)
    stock['date']=pd.to_datetime(stock.date)
    s=stock.set_index('date')['close'].astype(float).sort_index()
    if s.index.has_duplicates or not np.isfinite(s).all() or not (s>0).all():
        raise ValueError("Check underlying.csv for duplicate dates or invalid Close")
    print("SPY",len(s),s.index.min(),s.index.max(),flush=True)
    fields="date,contract_id,expiration,strike,bid,ask,delta,implied_volatility,gamma,volume"
    sql="SELECT "+fields+" FROM "+ident(name)+" WHERE type IN ('call','CALL','C','c')"
    if 'symbol' in cols[name]: sql+=" AND symbol='SPY'"
    # Keep one near-ATM call on each entry date. Rank only by contemporaneous data.
    candidates=[]
    audit=[]
    for j,f in enumerate(pd.read_sql_query(sql,c,chunksize=200000)):
        f['date']=pd.to_datetime(f.date)
        f['expiration']=pd.to_datetime(f.expiration)
        f['spot']=f.date.map(s)
        f['dte']=(f.expiration-f.date).dt.days
        f['distance']=(f.strike/f.spot-1).abs()
        f['term']=(f.dte-30).abs()
        f['spread']=f.ask-f.bid
        ok=(f.bid>0)&(f.ask>=f.bid)&(f.volume>0)&f.delta.between(.01,.99)&(f.implied_volatility>0)&(f.gamma>=0)
        ok &= f.distance.le(.02)&f.dte.between(25,35)
        audit.append([len(f),f.spot.isna().sum(),ok.sum()])
        candidates.append(rank(f.loc[ok]))
        if j%10==0: print('Read call rows',sum(a[0] for a in audit),flush=True)
    if not candidates: raise ValueError("No call rows. Check schema.txt")
    entries=rank(pd.concat(candidates)).sort_values('date')
    pd.DataFrame(audit,columns=['calls','no_spot','eligible']).to_csv(OUT/'audit.csv',index=False)
    if entries.empty: raise ValueError("No matching dates and eligible calls")
    entries.to_csv(OUT/'entries.csv',index=False)
    ids=set(entries.contract_id)
    frames=[]
    for f in pd.read_sql_query(sql,c,chunksize=200000):
        z=f[f.contract_id.isin(ids)].copy()
        if len(z): frames.append(z)
    quotes=pd.concat(frames)
    quotes['date']=pd.to_datetime(quotes.date)
    quotes['spot']=quotes.date.map(s)
    if quotes.duplicated(['contract_id','date']).any(): raise ValueError("Duplicate contract-date rows")
    quotes.sort_values(['contract_id','date']).to_csv(OUT/'quotes.csv',index=False)
    # Price sanity check only, not a reconstruction of spot.
    entries['below_intrinsic']=entries.ask+0.10 < (entries.spot-entries.strike).clip(lower=0)
    stats=entries.groupby(entries.date.dt.year).agg(entries=('date','size'),unique_calls=('contract_id','nunique'),median_delta=('delta','median'),below_intrinsic=('below_intrinsic','sum'))
    stats.to_csv(OUT/'years.csv')
    print(stats.to_string())
    print('Missing spot in call rows:',sum(a[1] for a in audit))
    print('Inspect missing dates, dividends, price adjustments and liquidity before fitting.')
def rank(f):
    return f.sort_values(['date','term','distance','spread','contract_id']).drop_duplicates('date')
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    fetch()
    with sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True) as con:
        select(con)
    print('Created',shutil.make_archive('real_sample','zip',OUT))
