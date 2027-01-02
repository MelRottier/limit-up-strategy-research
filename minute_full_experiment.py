"""全日线候选池 + 分钟线执行重建实验。

脚本在分钟数据同步完成后运行。它先用日线生成参数网格的候选超集，再用分钟线重建
09:30 开盘成交、开盘封板无法成交和盘中止损顺序。分钟数据没有 09:25 集合竞价
记录时，auction_status 会标记为 unavailable，并按保守规则使用 09:30 首根分钟。
冲击成本使用流动性层级、买卖方向和前 5 分钟成交额作为深度代理，参数只在训练期选择。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


WINDOWS = [10, 20, 40]
RATIOS = [1.0, 1.2, 1.5]
AMOUNTS = [5_000_000.0, 10_000_000.0, 20_000_000.0]
POSITIONS = [3, 5, 10]
# 本地可执行分钟副本覆盖 2021–2026，完整 2011–2026 分片保存在夸克云端。
SPLITS = {"train": (2021, 2022), "validation": (2023, 2024), "test": (2025, 2026)}


def build_daily_superset(daily_dir: str, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    glob = str(Path(daily_dir) / "*.parquet").replace("\\", "/")
    q = f"""
    WITH x AS (
        SELECT CAST(to_timestamp(ts / 1000) AS DATE) AS signal_date, symbol,
               open, high, low, close, volume, amount,
               lag(close) OVER (PARTITION BY symbol ORDER BY ts) AS prev_close,
               avg(amount) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS avg_amount10,
               avg(amount) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_amount20,
               avg(amount) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS avg_amount40,
               avg(volume) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING) AS avg_volume10,
               avg(volume) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_volume20,
               avg(volume) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN 40 PRECEDING AND 1 PRECEDING) AS avg_volume40,
               count(*) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS hist_n,
               lead(CAST(to_timestamp(ts / 1000) AS DATE)) OVER (PARTITION BY symbol ORDER BY ts) AS next_date,
               lead(open) OVER (PARTITION BY symbol ORDER BY ts) AS next_open,
               lead(high) OVER (PARTITION BY symbol ORDER BY ts) AS next_high,
               lead(low) OVER (PARTITION BY symbol ORDER BY ts) AS next_low,
               lead(close) OVER (PARTITION BY symbol ORDER BY ts) AS next_close
        FROM read_parquet('{glob}')
        WHERE symbol ~ '^[0-9]{{6}}\\.(XSHG|XSHE|XBSE)$'
    )
    SELECT *, CASE WHEN regexp_matches(symbol, '^(300|688)') THEN 0.20
                   WHEN regexp_matches(symbol, '^(4|8)') THEN 0.30 ELSE 0.10 END AS limit_pct,
           CASE WHEN regexp_matches(symbol, '^(300|688)') THEN 0.20
                   WHEN regexp_matches(symbol, '^(4|8)') THEN 0.30 ELSE 0.10 END AS next_limit_pct
    FROM x
    WHERE prev_close > 0 AND close >= prev_close * (1 + limit_pct) * 0.985
      AND hist_n >= 60 AND next_open IS NOT NULL AND next_close IS NOT NULL
      AND amount >= {min(AMOUNTS)}
    """
    df = con.execute(q).fetchdf()
    con.close()
    df.to_parquet(out / "daily_candidate_superset.parquet", index=False)
    return df


def minute_execution(candidates: pd.DataFrame, minute_dir: str, out: Path, stop: float = 0.05) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("cand", candidates[["signal_date", "symbol", "next_date", "close", "amount"]])
    chunks = []
    for year in sorted(candidates.signal_date.dt.year.unique()):
        files = str(Path(minute_dir) / str(year) / "*.parquet").replace("\\", "/")
        if not list(Path(minute_dir, str(year)).glob("*.parquet")):
            continue
        q = f"""
        SELECT c.signal_date, c.symbol, c.next_date, c.close AS signal_close, c.amount AS signal_amount,
               m.ts, m.open, m.high, m.low, m.close, m.volume, m.amount AS minute_amount
        FROM cand c JOIN read_parquet('{files}') m
          ON m.symbol = c.symbol
         AND CAST(to_timestamp(m.ts / 1000) AS DATE) = c.next_date
        """
        chunks.append(con.execute(q).fetchdf())
    con.close()
    if not chunks:
        raise FileNotFoundError("没有找到分钟线分片，请先完成 minute_data 同步")
    mins = pd.concat(chunks, ignore_index=True)
    mins["local_ts"] = pd.to_datetime(mins.ts, unit="ms", utc=True).dt.tz_convert("Asia/Shanghai")
    mins["clock"] = mins.local_ts.dt.hour * 60 + mins.local_ts.dt.minute
    rows = []
    for key, g in mins.groupby(["signal_date", "symbol"], sort=False):
        g = g.sort_values("local_ts")
        auction = g[(g.clock >= 9 * 60 + 20) & (g.clock < 9 * 60 + 30)]
        regular = g[(g.clock >= 9 * 60 + 30) & (g.clock <= 15 * 60)]
        if regular.empty:
            continue
        first = regular.iloc[0]
        first5 = regular.head(5)
        # 数据集通常从 09:30 开始，没有 09:25 集合竞价。存在 09:25 记录时优先使用它。
        if not auction.empty:
            a = auction.iloc[-1]
            entry = float(a.close)
            auction_status = "observed"
        else:
            entry = float(first.open)
            auction_status = "unavailable_09_25"
        sym = str(key[1])
        next_pct = 0.20 if sym.startswith(("300", "688")) else (0.30 if sym.startswith(("4", "8")) else 0.10)
        lim = float(g.signal_close.iloc[0]) * (1 + next_pct)
        locked = bool(first.close >= lim * 0.985 and abs(first.high - first.low) <= max(first.close * 0.002, 0.01)
                      and first5.close.min() >= lim * 0.985)
        if locked:
            rows.append({"signal_date": key[0], "symbol": key[1], "entry_fill": 0,
                         "entry_status": "open_locked_limit_up", "auction_status": auction_status,
                         "entry_price": entry, "exit_price": np.nan, "stop_triggered": 0,
                         "stop_filled": 0, "first5_amount": float(first5.minute_amount.sum()),
                         "last_close": float(regular.iloc[-1].close)})
            continue
        stop_price = entry * (1 - stop)
        after = regular[regular.local_ts >= first.local_ts]
        hit = after[after.low <= stop_price]
        if hit.empty:
            exit_price = float(regular.iloc[-1].close)
            stop_triggered = 0
            stop_filled = 0
        else:
            h = hit.iloc[0]
            # 若整根分钟被锁在跌停附近，则没有可靠的止损成交，保守地留到收盘。
            locked_down = abs(h.high - h.low) <= max(abs(h.close) * 0.002, 0.01) and h.close <= stop_price * 1.005
            if locked_down:
                exit_price = float(regular.iloc[-1].close)
                stop_filled = 0
            else:
                exit_price = stop_price
                stop_filled = 1
            stop_triggered = 1
        rows.append({"signal_date": key[0], "symbol": key[1], "entry_fill": 1,
                     "entry_status": "filled", "auction_status": auction_status,
                     "entry_price": entry, "exit_price": exit_price, "stop_triggered": stop_triggered,
                     "stop_filled": stop_filled, "first5_amount": float(first5.minute_amount.sum()),
                     "last_close": float(regular.iloc[-1].close)})
    ex = pd.DataFrame(rows)
    ex.to_parquet(out / "minute_execution.parquet", index=False)
    return ex


def apply_cost(df: pd.DataFrame, capital: float, max_positions: int, model: dict) -> pd.DataFrame:
    x = df.copy()
    x["gross_return"] = np.where(x.entry_fill == 1, x.exit_price / x.entry_price - 1, 0.0)
    signal_amount = x["signal_amount"] if "signal_amount" in x.columns else x["amount"]
    x["tier"] = pd.cut(signal_amount, [-np.inf, 20_000_000, 100_000_000, np.inf], labels=["low", "mid", "high"])
    base = x.tier.map(model["base_bp"]).astype(float) / 10000.0
    depth = model["depth_bp"] / 10000.0 * np.sqrt(np.minimum((capital / max_positions) / x.first5_amount.clip(lower=1.0), 1.0))
    x["impact_cost"] = np.where(x.entry_fill == 1, base * model["buy_mult"] + base * model["sell_mult"] + depth, 0.0)
    x["net_return"] = x.gross_return - x.impact_cost - 0.0015
    x.loc[x.entry_fill == 0, "net_return"] = 0.0
    return x


def score(x: pd.DataFrame) -> dict:
    if x.empty:
        return {"trades": 0, "days": 0, "avg_return": None, "median_return": None, "win_rate": None, "unfilled_rate": None}
    d = x.groupby("signal_date").net_return.mean()
    return {"trades": int(len(x)), "days": int(len(d)), "avg_return": float(x.net_return.mean()),
            "median_return": float(x.net_return.median()), "win_rate": float((x.net_return > 0).mean()),
            "unfilled_rate": float((x.entry_fill == 0).mean()), "stop_rate": float(x.stop_triggered.mean()),
            "non_compounded_return": float(d.sum())}


def main(args: argparse.Namespace):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cand_path = out / "daily_candidate_superset.parquet"
    candidates = pd.read_parquet(cand_path) if cand_path.exists() else build_daily_superset(args.daily_dir, out)
    candidates["signal_date"] = pd.to_datetime(candidates.signal_date)
    candidates["next_date"] = pd.to_datetime(candidates.next_date)
    exec_path = out / "minute_execution.parquet"
    execution = pd.read_parquet(exec_path) if exec_path.exists() else minute_execution(candidates, args.minute_dir, out)
    execution["signal_date"] = pd.to_datetime(execution.signal_date)
    candidates = candidates.merge(execution[["signal_date", "symbol", "entry_fill", "entry_status", "auction_status", "entry_price", "exit_price", "stop_triggered", "stop_filled", "first5_amount", "last_close"]], on=["signal_date", "symbol"], how="inner")

    cost_models = [
        {"name": "liquidity_depth_v1", "base_bp": {"low": 35, "mid": 20, "high": 10}, "depth_bp": 25, "buy_mult": 1.10, "sell_mult": 1.00},
        {"name": "liquidity_depth_v2", "base_bp": {"low": 45, "mid": 25, "high": 12}, "depth_bp": 35, "buy_mult": 1.10, "sell_mult": 1.10},
        {"name": "liquidity_depth_v3", "base_bp": {"low": 30, "mid": 18, "high": 8}, "depth_bp": 20, "buy_mult": 1.05, "sell_mult": 1.00},
    ]
    grid_rows = []
    for window in WINDOWS:
        amount_col = f"avg_amount{window}"
        vol_col = f"avg_volume{window}"
        candidates[f"volume_ratio{window}"] = candidates.volume / candidates[vol_col].replace(0, np.nan)
        for ratio in RATIOS:
            for amount in AMOUNTS:
                pool = candidates[(candidates.amount >= amount) & (candidates[amount_col] >= amount) & (candidates[f"volume_ratio{window}"] >= ratio)].copy()
                for positions in POSITIONS:
                    pool["rank"] = pool.groupby("signal_date")[f"volume_ratio{window}"].rank(method="first", ascending=False)
                    selected = pool[pool["rank"] <= positions].copy()
                    for model in cost_models:
                        r = apply_cost(selected, args.capital, positions, model)
                        r["window"] = window; r["ratio"] = ratio; r["amount_threshold"] = amount; r["max_positions"] = positions; r["cost_model"] = model["name"]
                        for split, (lo, hi) in SPLITS.items():
                            z = r[r.signal_date.dt.year.between(lo, hi)]
                            m = score(z)
                            grid_rows.append({"split": split, "window": window, "ratio": ratio, "amount_threshold": amount, "max_positions": positions, "cost_model": model["name"], **m})
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(out / "minute_parameter_grid.csv", index=False, encoding="utf-8-sig")
    train = grid[grid.split == "train"].sort_values(["avg_return", "win_rate"], ascending=False)
    best = train.iloc[0].to_dict()
    locked = grid[(grid.window == best["window"]) & (grid.ratio == best["ratio"]) & (grid.amount_threshold == best["amount_threshold"]) & (grid.max_positions == best["max_positions"]) & (grid.cost_model == best["cost_model"])].copy()
    locked.to_csv(out / "minute_locked_parameter_evaluation.csv", index=False, encoding="utf-8-sig")

    # 测试期一次性参数扰动报告，不能改变锁定参数。
    test_grid = grid[grid.split == "test"].sort_values("avg_return", ascending=False)
    test_grid.to_csv(out / "minute_test_parameter_perturbation.csv", index=False, encoding="utf-8-sig")

    # 选定参数的逐笔结果。
    chosen_model = next(m for m in cost_models if m["name"] == best["cost_model"])
    selected = candidates[(candidates.amount >= best["amount_threshold"]) & (candidates[f"avg_amount{int(best['window'])}"] >= best["amount_threshold"]) & (candidates[f"volume_ratio{int(best['window'])}"] >= best["ratio"])].copy()
    selected["rank"] = selected.groupby("signal_date")[f"volume_ratio{int(best['window'])}"].rank(method="first", ascending=False)
    selected = selected[selected["rank"] <= best["max_positions"]]
    selected = apply_cost(selected, args.capital, int(best["max_positions"]), chosen_model)
    selected.to_csv(out / "minute_locked_trades.csv", index=False, encoding="utf-8-sig")

    # 基准。指数采用 t 收盘到 t+1 收盘的收益，随机涨停样本和去量能策略复用同一执行表。
    bench_rows = []
    signal_dates = pd.Series(selected.signal_date.unique())
    for p in sorted(Path(args.index_dir).glob("*.parquet")):
        idx = pd.read_parquet(p).sort_values("date")
        idx["date"] = pd.to_datetime(idx.date)
        idx["ret_next_close"] = idx.close.shift(-1) / idx.close - 1
        z = idx[idx.date.isin(signal_dates)].ret_next_close.dropna()
        if not z.empty:
            bench_rows.append({"benchmark": p.stem, "days": int(len(z)), "avg_return": float(z.mean()), "median_return": float(z.median()), "win_rate": float((z > 0).mean())})
    # 全市场等权和随机涨停样本，使用不含分钟未来信息的日线候选池。
    d = candidates.copy()
    d["rank_any"] = d.groupby("signal_date").amount.rank(method="first", ascending=False)
    market = d.sort_values(["symbol", "signal_date"]).copy()
    market["ret_next_close"] = market.next_close / market.close - 1
    md = market[market.signal_date.isin(signal_dates)].groupby("signal_date").ret_next_close.mean().dropna()
    if not md.empty:
        bench_rows.append({"benchmark": "limitup_pool_equal_weight", "days": int(len(md)), "avg_return": float(md.mean()), "median_return": float(md.median()), "win_rate": float((md > 0).mean())})
    rng = np.random.default_rng(42)
    random_rows = []
    for date, g in d.groupby("signal_date"):
        n = int(selected[selected.signal_date == date].shape[0])
        if n <= 0: continue
        random_rows.append(g.sample(n=min(n, len(g)), random_state=int(rng.integers(0, 2**31 - 1))))
    if random_rows:
        random = pd.concat(random_rows, ignore_index=True)
        rr = apply_cost(random, args.capital, int(best["max_positions"]), chosen_model)
        bench_rows.append({"benchmark": "random_limitup_sample", **score(rr)})
    novol = d.copy()
    novol["rank_novol"] = novol.groupby("signal_date").amount.rank(method="first", ascending=False)
    novol = novol[novol.rank_novol <= int(best["max_positions"])].copy()
    novol = apply_cost(novol, args.capital, int(best["max_positions"]), chosen_model)
    bench_rows.append({"benchmark": "no_volume_filter_limitup", **score(novol)})
    pd.DataFrame(bench_rows).to_csv(out / "minute_benchmarks.csv", index=False, encoding="utf-8-sig")

    summary = {"best_train_parameters": best, "locked_evaluation": locked.to_dict("records"), "test_top_perturbation_preview": test_grid.head(10).to_dict("records"), "execution_rows": int(len(execution)), "auction_unavailable_rate": float((execution.auction_status == "unavailable_09_25").mean()), "open_locked_rate": float((execution.entry_status == "open_locked_limit_up").mean()), "stop_unfilled_rate_among_triggers": float(execution.loc[execution.stop_triggered == 1, "stop_filled"].eq(0).mean()) if (execution.stop_triggered == 1).any() else 0.0}
    (out / "minute_experiment_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--daily-dir", default="daily_data")
    p.add_argument("--minute-dir", default="minute_data")
    p.add_argument("--out", default="minute_experiment_results")
    p.add_argument("--index-dir", default="index_data")
    p.add_argument("--capital", type=float, default=5_000_000)
    main(p.parse_args())
