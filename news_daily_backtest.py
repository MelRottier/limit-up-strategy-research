"""日线打板候选池 + 上市公司公告因子回测。

新闻公告只有公告日期，没有发布时间，因此公告日期当天不参与当日收盘信号，
只允许在 ann_date < signal_date 的信号中使用。脚本只读取 Parquet，使用 DuckDB
流式聚合，适合在内存有限的笔记本或云服务器上运行。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd


RISK_WORDS = [
    "预亏", "预减", "减持", "问询", "诉讼", "处罚", "退市", "违规", "商誉",
    "担保", "质押", "风险", "警示", "立案", "调查", "冻结", "违约", "亏损",
]
POSITIVE_WORDS = [
    "回购", "增持", "中标", "订单", "业绩预增", "预增", "突破", "获批", "投产",
    "签约", "重大合同", "分红", "派息", "重组", "并购", "募资", "获奖",
]


def sql_word_count(column: str, words: list[str]) -> str:
    terms = [f"CASE WHEN instr(coalesce({column}, ''), '{w}') > 0 THEN 1 ELSE 0 END" for w in words]
    return "(" + " + ".join(terms) + ")"


def metrics(df: pd.DataFrame, ret_col: str = "net_return") -> dict:
    if df.empty:
        return {"trades": 0, "days": 0, "avg_return": None, "median_return": None, "win_rate": None}
    r = pd.to_numeric(df[ret_col], errors="coerce").dropna()
    daily = df.loc[r.index].groupby("signal_date")[ret_col].mean()
    return {
        "trades": int(len(r)),
        "days": int(len(daily)),
        "avg_return": float(r.mean()),
        "median_return": float(r.median()),
        "win_rate": float((r > 0).mean()),
        "non_compounded_return": float(daily.sum()),
        "compound_return": float((1 + daily).prod() - 1),
    }


def run(args: argparse.Namespace) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    daily_glob = str(Path(args.daily_dir) / "*.parquet").replace("\\", "/")
    ann_glob = str(Path(args.ann_dir) / "*.parquet").replace("\\", "/")
    risk_expr = sql_word_count("title", RISK_WORDS)
    positive_expr = sql_word_count("title", POSITIVE_WORDS)

    # 先按交易日和股票构造日线特征。lead() 只用于事后评价，不进入信号排序。
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE bars AS
        WITH x AS (
            SELECT
                CAST(to_timestamp(ts / 1000) AS DATE) AS d,
                symbol, open, high, low, close, volume, amount,
                lag(close) OVER (PARTITION BY symbol ORDER BY ts) AS prev_close,
                avg(amount) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_amount20,
                avg(volume) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) AS avg_volume20,
                count(*) OVER (PARTITION BY symbol ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS hist_n,
                lead(CAST(to_timestamp(ts / 1000) AS DATE)) OVER (PARTITION BY symbol ORDER BY ts) AS next_date,
                lead(open) OVER (PARTITION BY symbol ORDER BY ts) AS next_open,
                lead(high) OVER (PARTITION BY symbol ORDER BY ts) AS next_high,
                lead(low) OVER (PARTITION BY symbol ORDER BY ts) AS next_low,
                lead(close) OVER (PARTITION BY symbol ORDER BY ts) AS next_close
            FROM read_parquet('{daily_glob}')
            WHERE symbol ~ '^[0-9]{{6}}\\.(XSHG|XSHE|XBSE)$'
        )
        SELECT *,
            CASE
                WHEN regexp_matches(symbol, '^(300|688)') THEN 0.20
                WHEN regexp_matches(symbol, '^(4|8)') THEN 0.30
                ELSE 0.10
            END AS limit_pct
        FROM x
        WHERE d BETWEEN DATE '{args.start}' AND DATE '{args.end}'
    """)

    # 公告因子按公告日汇总。公告日期当天不对当日信号可见。
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ann_daily AS
        SELECT
            CAST(ann_date AS DATE) AS ann_date,
            symbol,
            count(*)::INTEGER AS ann_count,
            sum({risk_expr})::INTEGER AS risk_count,
            sum({positive_expr})::INTEGER AS positive_count
        FROM read_parquet('{ann_glob}')
        WHERE symbol ~ '^[0-9]{{6}}\\.(XSHG|XSHE|XBSE)$'
        GROUP BY 1, 2
    """)

    # 只对日线涨停候选做公告范围连接，避免把 400 万公告和 750 万日线全量笛卡尔连接。
    con.execute("""
        CREATE OR REPLACE TEMP TABLE candidates AS
        SELECT *
        FROM bars
        WHERE prev_close > 0 AND close > 0
          AND close >= prev_close * (1 + limit_pct) * 0.985
          AND amount >= 10000000
          AND avg_amount20 >= 10000000
          AND avg_volume20 > 0
          AND volume / avg_volume20 >= 1.20
          AND hist_n >= 60
          AND next_open IS NOT NULL AND next_close IS NOT NULL
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE scored AS
        SELECT
            c.*,
            coalesce(sum(CASE WHEN a.ann_date >= c.d - INTERVAL 5 DAY AND a.ann_date < c.d THEN a.ann_count ELSE 0 END), 0)::INTEGER AS ann_count_5d,
            coalesce(sum(CASE WHEN a.ann_date >= c.d - INTERVAL 20 DAY AND a.ann_date < c.d THEN a.ann_count ELSE 0 END), 0)::INTEGER AS ann_count_20d,
            coalesce(sum(CASE WHEN a.ann_date >= c.d - INTERVAL 5 DAY AND a.ann_date < c.d THEN a.risk_count ELSE 0 END), 0)::INTEGER AS risk_count_5d,
            coalesce(sum(CASE WHEN a.ann_date >= c.d - INTERVAL 20 DAY AND a.ann_date < c.d THEN a.risk_count ELSE 0 END), 0)::INTEGER AS risk_count_20d,
            coalesce(sum(CASE WHEN a.ann_date >= c.d - INTERVAL 5 DAY AND a.ann_date < c.d THEN a.positive_count ELSE 0 END), 0)::INTEGER AS positive_count_5d,
            coalesce(sum(CASE WHEN a.ann_date >= c.d - INTERVAL 20 DAY AND a.ann_date < c.d THEN a.positive_count ELSE 0 END), 0)::INTEGER AS positive_count_20d
        FROM candidates c
        LEFT JOIN ann_daily a ON a.symbol = c.symbol
          AND a.ann_date >= c.d - INTERVAL 20 DAY
          AND a.ann_date < c.d
        GROUP BY ALL
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE scored2 AS
        SELECT *,
            volume / NULLIF(avg_volume20, 0) AS volume_ratio,
            positive_count_5d - risk_count_5d AS news_net_5d,
            CASE WHEN ann_count_20d = 0 THEN 0.0 ELSE ann_count_5d / (ann_count_20d / 4.0) END AS news_heat_5d
        FROM scored
    """)

    # 固定规则，不使用测试期结果调参。基线保留原有量能排序，新闻版先排除风险公告再按净情绪和热度排序。
    con.execute("""
        CREATE OR REPLACE TEMP TABLE baseline AS
        SELECT *, row_number() OVER (PARTITION BY d ORDER BY volume_ratio DESC, amount DESC, symbol) AS rank_in_day
        FROM scored2
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE news_ranked AS
        SELECT *, row_number() OVER (
            PARTITION BY d
            ORDER BY (risk_count_5d = 0) DESC, news_net_5d DESC, news_heat_5d DESC, volume_ratio DESC, amount DESC, symbol
        ) AS rank_in_day
        FROM scored2
        WHERE risk_count_5d <= {int(args.max_risk_5d)}
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE news_veto_ranked AS
        SELECT *, row_number() OVER (
            PARTITION BY d ORDER BY volume_ratio DESC, amount DESC, symbol
        ) AS rank_in_day
        FROM scored2
        WHERE risk_count_5d = 0
    """)

    def fetch(group: str) -> pd.DataFrame:
        table = "baseline" if group == "baseline" else "news_ranked"
        return con.execute(f"""
            SELECT
                '{group}' AS strategy, d AS signal_date, next_date, symbol, close, amount,
                volume_ratio, ann_count_5d, ann_count_20d, risk_count_5d, risk_count_20d,
                positive_count_5d, positive_count_20d, news_net_5d, news_heat_5d,
                next_open, next_high, next_low, next_close, rank_in_day,
                CASE WHEN next_low <= next_open * 0.95 THEN -0.05 ELSE next_close / next_open - 1 END - 0.0015 AS net_return,
                CASE WHEN next_low <= next_open * 0.95 THEN 1 ELSE 0 END AS stop_triggered
            FROM {table}
            WHERE rank_in_day <= {int(args.max_positions)}
            ORDER BY signal_date, rank_in_day
        """).fetchdf()

    base = fetch("baseline")
    news = fetch("news")
    veto = con.execute(f"""
        SELECT 'news_risk_veto' AS strategy, d AS signal_date, next_date, symbol, close, amount,
               volume_ratio, ann_count_5d, ann_count_20d, risk_count_5d, risk_count_20d,
               positive_count_5d, positive_count_20d, news_net_5d, news_heat_5d,
               next_open, next_high, next_low, next_close, rank_in_day,
               CASE WHEN next_low <= next_open * 0.95 THEN -0.05 ELSE next_close / next_open - 1 END - 0.0015 AS net_return,
               CASE WHEN next_low <= next_open * 0.95 THEN 1 ELSE 0 END AS stop_triggered
        FROM news_veto_ranked
        WHERE rank_in_day <= {int(args.max_positions)}
        ORDER BY signal_date, rank_in_day
    """).fetchdf()
    trades = pd.concat([base, news, veto], ignore_index=True)
    trades.to_csv(out / "news_daily_trades.csv", index=False, encoding="utf-8-sig")

    latest = con.execute(f"""
        SELECT d AS signal_date, symbol, close, amount, volume_ratio,
               ann_count_5d, ann_count_20d, risk_count_5d, positive_count_5d,
               news_net_5d, news_heat_5d, rank_in_day
        FROM news_veto_ranked
        WHERE d = (SELECT max(d) FROM news_veto_ranked)
          AND rank_in_day <= {int(args.max_positions)}
        ORDER BY rank_in_day
    """).fetchdf()
    latest.to_csv(out / "latest_news_selection.csv", index=False, encoding="utf-8-sig")

    # 每日组合等权收益和年度统计。
    daily = trades.groupby(["strategy", "signal_date"], as_index=False)["net_return"].mean()
    daily.to_csv(out / "news_daily_portfolio.csv", index=False, encoding="utf-8-sig")
    annual_rows = []
    for (strategy, year), g in trades.assign(year=trades.signal_date.dt.year).groupby(["strategy", "year"]):
        annual_rows.append({"strategy": strategy, "year": int(year), **metrics(g)})
    annual = pd.DataFrame(annual_rows)
    annual.to_csv(out / "news_daily_annual_metrics.csv", index=False, encoding="utf-8-sig")

    summary = {
        "data": {"daily_glob": daily_glob, "ann_glob": ann_glob, "start": args.start, "end": args.end},
        "rules": {
            "signal": "t日收盘后形成涨停候选，t+1日开盘执行",
            "announcement_availability": "ann_date < signal_date，公告日期当天不使用",
            "max_positions": args.max_positions,
            "risk_filter": f"news策略 risk_count_5d <= {args.max_risk_5d}",
            "cost": "15 bp，次日最低价跌破开盘价5%按-5%止损",
        },
        "baseline": metrics(base),
        "news": metrics(news),
        "news_risk_veto": metrics(veto),
        "candidate_counts": {
            "limit_up_candidates": int(con.execute("SELECT count(*) FROM scored2").fetchone()[0]),
            "baseline_trades": int(len(base)),
            "news_trades": int(len(news)),
            "news_risk_veto_trades": int(len(veto)),
            "news_trade_days": int(news.signal_date.nunique()),
        },
    }
    (out / "news_daily_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    con.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--daily-dir", default="daily_data")
    p.add_argument("--ann-dir", default="news_data/announcements")
    p.add_argument("--out", default="news_daily_results")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default="2026-12-31")
    p.add_argument("--max-positions", type=int, default=5)
    p.add_argument("--max-risk-5d", type=int, default=3)
    run(p.parse_args())
