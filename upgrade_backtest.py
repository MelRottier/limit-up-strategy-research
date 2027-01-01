import os, json, glob, math
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb

BASE = '/root/autodl-tmp'
RES = f'{BASE}/full_strategy_results'
OUT = f'{BASE}/upgrade_strategy_results'
DATA = f'{BASE}/quark-data'
os.makedirs(OUT, exist_ok=True)

trades = pd.read_csv(f'{RES}/trades_full.csv')
for c in ['trade_date','next_date']:
    if c in trades.columns:
        trades[c] = pd.to_datetime(trades[c], errors='coerce')
if 'next_date' not in trades.columns:
    trades['next_date'] = trades['trade_date'] + pd.offsets.BDay(1)
for c in ['net_return_5pct','next_close_return','next_intraday_low_return','next_open_locked','amount','next_open','next_close','next_low','open']:
    if c in trades.columns:
        trades[c] = pd.to_numeric(trades[c], errors='coerce')
trades = trades.dropna(subset=['trade_date','symbol']).copy()

# Core metric helpers
def metric_frame(df, ret_col):
    if len(df)==0:
        return {'trades':0,'symbols':0,'avg_return':None,'median_return':None,'win_rate':None,'locked_rate':None}
    r = pd.to_numeric(df[ret_col], errors='coerce').dropna()
    return {'trades':int(len(r)), 'symbols':int(df.loc[r.index,'symbol'].nunique()),
            'avg_return':float(r.mean()), 'median_return':float(r.median()),
            'win_rate':float((r>0).mean()),
            'locked_rate':float(pd.to_numeric(df.loc[r.index,'next_open_locked'],errors='coerce').fillna(0).mean()) if 'next_open_locked' in df else None}

def daily_metrics(df, ret_col):
    if len(df)==0: return {'days':0,'arithmetic_daily':None,'non_compounded_return':None,'compound_return':None,'max_drawdown':None}
    x = df[['trade_date',ret_col]].dropna().copy()
    if len(x)==0: return {'days':0,'arithmetic_daily':None,'non_compounded_return':None,'compound_return':None,'max_drawdown':None}
    d = x.groupby('trade_date')[ret_col].mean().sort_index()
    wealth = (1+d).cumprod()
    dd = wealth/wealth.cummax()-1
    return {'days':int(len(d)), 'arithmetic_daily':float(d.mean()), 'non_compounded_return':float(d.sum()), 'compound_return':float(wealth.iloc[-1]-1), 'max_drawdown':float(dd.min())}

# 1. Sample minute validation. This is a partial validation because only one file is present.
minute_files = sorted(glob.glob(f'{DATA}/stock/1m/2024/*.parquet'))
minute_validation = {'files':minute_files, 'status':'no_sample'}
if minute_files:
    con = duckdb.connect()
    mp = minute_files[0]
    try:
        q = f"""
        WITH m AS (
          SELECT symbol, CAST(to_timestamp(ts/1000) AS DATE) AS d, ts, open, high, low, close
          FROM read_parquet('{mp}')
        ), ma AS (
          SELECT symbol, d,
            arg_min(open, ts) AS minute_open,
            max(high) AS minute_high,
            min(low) AS minute_low,
            arg_max(close, ts) AS minute_close,
            count(*) AS minute_rows
          FROM m GROUP BY symbol,d
        ), da AS (
          SELECT symbol, CAST(to_timestamp(ts/1000) AS DATE) AS d, open AS daily_open, high AS daily_high, low AS daily_low, close AS daily_close
          FROM read_parquet('{DATA}/stock/1d/2024.parquet')
        )
        SELECT count(*) AS matched,
          median(abs(minute_open-daily_open)/NULLIF(daily_open,0)) AS open_abs_pct,
          median(abs(minute_high-daily_high)/NULLIF(daily_high,0)) AS high_abs_pct,
          median(abs(minute_low-daily_low)/NULLIF(daily_low,0)) AS low_abs_pct,
          median(abs(minute_close-daily_close)/NULLIF(daily_close,0)) AS close_abs_pct,
          avg(minute_rows) AS avg_minute_rows
        FROM ma JOIN da USING(symbol,d)
        """
        row = con.execute(q).fetchone()
        minute_validation = {'files':minute_files,'status':'sample_only','matched_pairs':int(row[0] or 0),
          'median_open_abs_pct':float(row[1] or 0),'median_high_abs_pct':float(row[2] or 0),
          'median_low_abs_pct':float(row[3] or 0),'median_close_abs_pct':float(row[4] or 0),
          'avg_minute_rows_per_symbol_day':float(row[5] or 0)}
    except Exception as e:
        minute_validation = {'files':minute_files,'status':'error','error':repr(e)}
    finally:
        con.close()

# 2. Stop-loss and cost perturbations using observed next-day path.
param_rows=[]
for stop in [0.03,0.05,0.07]:
    x=trades.copy()
    low = pd.to_numeric(x.get('next_intraday_low_return',np.nan),errors='coerce')
    close = pd.to_numeric(x.get('next_close_return',np.nan),errors='coerce')
    base = np.where(low <= -stop, -stop, close)
    for cost_bp in [10,15,30]:
        ret = base - cost_bp/10000.0
        tmp=x[['trade_date','symbol']].copy(); tmp['ret']=ret
        if 'next_open_locked' in x.columns: tmp['next_open_locked']=x['next_open_locked'].values
        tmp=tmp.dropna(subset=['ret'])
        dm=daily_metrics(tmp,'ret')
        param_rows.append({'stop_loss':stop,'cost_bp':cost_bp,**metric_frame(tmp,'ret'),**dm})
param_df=pd.DataFrame(param_rows)
param_df.to_csv(f'{OUT}/parameter_sensitivity.csv',index=False)

# 3. Capacity and market-impact model.
# Position size = capital / 5. Impact is 5bp + 25bp * sqrt(participation), doubled for buy and sell.
cap_rows=[]
for capital in [1_000_000,5_000_000,20_000_000]:
    x=trades.copy()
    position=capital/5.0
    amount=pd.to_numeric(x['amount'],errors='coerce').clip(lower=1.0)
    participation=position/amount
    impact_oneway=0.0005 + 0.0025*np.sqrt(np.minimum(participation,1.0))
    total_cost=0.0015 + 2*impact_oneway
    x['participation']=participation
    x['impact_cost']=total_cost
    x['capacity_executable']=(participation<=0.20)
    x['capacity_ret']=pd.to_numeric(x['net_return_5pct'],errors='coerce')-total_cost
    # Exclude trades exceeding 20% of reported daily turnover.
    ex=x[x['capacity_executable']].copy()
    dm=daily_metrics(ex,'capacity_ret')
    m=metric_frame(ex,'capacity_ret')
    cap_rows.append({'capital':capital,'position_notional':position,'executable_rate':float(x['capacity_executable'].mean()),**m,**dm,
                     'mean_participation':float(participation.replace([np.inf,-np.inf],np.nan).dropna().mean()),
                     'median_impact_cost_bp':float(np.nanmedian(total_cost)*10000)})
cap_df=pd.DataFrame(cap_rows)
cap_df.to_csv(f'{OUT}/capacity_metrics.csv',index=False)

# 4. Rolling train/validation/test windows. Parameters are held fixed. This evaluates stability out of sample.
roll_rows=[]
all_dates=sorted(pd.to_datetime(trades['trade_date'].dropna().dt.year.unique()))
for test_year in range(2016,2027):
    train_start=test_year-5; train_end=test_year-2; val_year=test_year-1
    train=trades[(trades.trade_date.dt.year>=train_start)&(trades.trade_date.dt.year<=train_end)]
    val=trades[trades.trade_date.dt.year==val_year]
    test=trades[trades.trade_date.dt.year==test_year]
    for name,df in [('train',train),('validation',val),('test',test)]:
        m=metric_frame(df,'net_return_5pct')
        roll_rows.append({'test_year':test_year,'window':name,'train_years':f'{train_start}-{train_end}','validation_year':val_year,**m})
roll_df=pd.DataFrame(roll_rows)
roll_df.to_csv(f'{OUT}/rolling_metrics.csv',index=False)

# 5. Benchmark. Equal-weight market next-day close-to-close return from all daily bars.
benchmark_rows=[]
try:
    con=duckdb.connect()
    q=f"""
    WITH b AS (
      SELECT CAST(to_timestamp(ts/1000) AS DATE) d, symbol, close,
        lag(close) OVER (PARTITION BY symbol ORDER BY ts) prev_close
      FROM read_parquet('{DATA}/stock/1d/*.parquet')
    ), r AS (
      SELECT d, close/prev_close-1 AS ret FROM b WHERE prev_close>0 AND close>0
    ), dr AS (
      SELECT d, avg(ret) AS market_ret FROM r GROUP BY d ORDER BY d
    ) SELECT min(d), max(d), count(*), avg(market_ret), median(market_ret), avg(CASE WHEN market_ret>0 THEN 1 ELSE 0 END) FROM dr
    """
    row=con.execute(q).fetchone()
    benchmark_rows.append({'benchmark':'equal_weight_all_stocks','start':str(row[0]),'end':str(row[1]),'days':int(row[2]),'avg_daily_return':float(row[3]),'median_daily_return':float(row[4]),'positive_day_rate':float(row[5])})
except Exception as e:
    benchmark_rows.append({'benchmark':'equal_weight_all_stocks','error':repr(e)})
finally:
    try: con.close()
    except: pass
# Strategy arithmetic daily and compound results
for mode, path in [('strategy_optimistic',f'{RES}/daily_optimistic.csv'),('strategy_conservative',f'{RES}/daily_conservative_open.csv')]:
    try:
        d=pd.read_csv(path)
        retcol='portfolio_return' if 'portfolio_return' in d.columns else [c for c in d.columns if c not in ('trade_date','date','next_date','equity_return')][-1]
        r=pd.to_numeric(d[retcol],errors='coerce').dropna()
        w=(1+r).cumprod()
        benchmark_rows.append({'benchmark':mode,'days':int(len(r)),'avg_daily_return':float(r.mean()),'median_daily_return':float(r.median()),'positive_day_rate':float((r>0).mean()),'non_compounded_return':float(r.sum()),'compound_return':float(w.iloc[-1]-1)})
    except Exception as e:
        benchmark_rows.append({'benchmark':mode,'error':repr(e)})
pd.DataFrame(benchmark_rows).to_csv(f'{OUT}/benchmark_metrics.csv',index=False)

# 6. Equal-weight and non-compounded trade statistics plus summary.
base=metric_frame(trades,'net_return_5pct')
dm=daily_metrics(trades,'net_return_5pct')
summary={'upgrade_version':'v2','trade_count':int(len(trades)), 'base_trade_metrics':base, 'base_daily_metrics':dm,
         'minute_validation':minute_validation,
         'artifacts':['parameter_sensitivity.csv','capacity_metrics.csv','rolling_metrics.csv','benchmark_metrics.csv']}
Path(f'{OUT}/upgrade_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))
print('PARAMETER_SENSITIVITY')
print(param_df.to_string(index=False))
print('CAPACITY')
print(cap_df.to_string(index=False))
print('BENCHMARK')
print(pd.DataFrame(benchmark_rows).to_string(index=False))
