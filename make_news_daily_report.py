from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "news_daily_results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

trades = pd.read_csv(RES / "news_daily_trades.csv", parse_dates=["signal_date"])
summary = json.loads((RES / "news_daily_summary.json").read_text(encoding="utf-8"))

rows = []
for strategy, g in trades.groupby("strategy"):
    for period, x in [("全样本", g), ("测试期2023-2026", g[g.signal_date.dt.year >= 2023])]:
        rows.append({
            "策略": strategy, "区间": period, "交易笔数": len(x),
            "平均收益": x.net_return.mean(), "中位数收益": x.net_return.median(),
            "胜率": (x.net_return > 0).mean(), "止损率": x.stop_triggered.mean(),
        })
metrics = pd.DataFrame(rows)
metrics.to_csv(RES / "news_daily_period_metrics.csv", index=False, encoding="utf-8-sig")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
plot = metrics[metrics["区间"] == "测试期2023-2026"].copy()
order = ["baseline", "news", "news_risk_veto"]
plot["排序"] = plot["策略"].map({x: i for i, x in enumerate(order)})
plot = plot.sort_values("排序")
axes[0].bar(plot["策略"], plot["平均收益"] * 100, color=["#4e79a7", "#e15759", "#59a14f"])
axes[0].axhline(0, color="black", linewidth=.8)
axes[0].set_ylabel("平均单笔收益（%）")
axes[0].set_title("测试期收益比较")
axes[0].tick_params(axis="x", rotation=20)
for i, v in enumerate(plot["平均收益"] * 100): axes[0].text(i, v, f"{v:.2f}%", ha="center", va="bottom" if v >= 0 else "top")

axes[1].bar(plot["策略"], plot["胜率"] * 100, color=["#4e79a7", "#e15759", "#59a14f"])
axes[1].set_ylabel("胜率（%）")
axes[1].set_title("测试期胜率比较")
axes[1].tick_params(axis="x", rotation=20)
for i, v in enumerate(plot["胜率"] * 100): axes[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(CHARTS / "news_daily_strategy_comparison.png", dpi=180)
plt.close(fig)

# 日收益累计曲线。展示非复利等权组合的累计收益，避免极端复利值误读。
daily = pd.read_csv(RES / "news_daily_portfolio.csv", parse_dates=["signal_date"])
fig, ax = plt.subplots(figsize=(12, 5))
for strategy, g in daily.groupby("strategy"):
    g = g.sort_values("signal_date")
    ax.plot(g.signal_date, g.net_return.cumsum() * 100, label=strategy)
ax.axhline(0, color="black", linewidth=.8)
ax.set_title("日线策略非复利累计收益")
ax.set_ylabel("累计收益（%）")
ax.legend()
fig.tight_layout()
fig.savefig(CHARTS / "news_daily_cumulative_noncompounded.png", dpi=180)
plt.close(fig)

latest = pd.read_csv(RES / "latest_news_selection.csv")
def pct(x): return "—" if pd.isna(x) else f"{x * 100:.2f}%"

report = f"""# 财经新闻公告因子 + 日线打板选股实验报告

## 结论

本次实验把夸克财经新闻语料中的**上市公司公告标题**与 A 股日线行情连接，先完成了可直接按股票代码对齐的公告版本。公告日期没有发布时间，因此公告只在 `ann_date < signal_date` 时进入信号，公告日期当天不会被当日收盘选股使用。

在固定的日线涨停候选池、流动性过滤、次日开盘交易和 15 bp 成本模型下，公告因子更适合作为风险过滤器。测试期 2023–2026 的结果见下表。

| 策略 | 交易笔数 | 平均收益 | 中位数收益 | 胜率 | 止损率 |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(
    f"| {r['策略']} · {r['区间']} | {int(r['交易笔数'])} | {pct(r['平均收益'])} | {pct(r['中位数收益'])} | {r['胜率']*100:.2f}% | {r['止损率']*100:.2f}% |"
    for _, r in metrics[metrics["区间"] == "测试期2023-2026"].iterrows()
) + f"""

推荐的公告版本是 `news_risk_veto`。它排除近 5 个自然日内风险词公告命中数大于 0 的涨停候选，再按量能排序。全样本中该版本平均收益为 {summary['news_risk_veto']['avg_return']*100:.3f}%，胜率为 {summary['news_risk_veto']['win_rate']*100:.2f}%。新闻净情绪直接排序版本表现较弱，因此没有把它作为默认选股规则。

## 数据与处理

- 日线数据：`daily_data/2021.parquet` 至 `daily_data/2026.parquet`
- 公告数据：`news_data/announcements/2021.parquet` 至 `2026.parquet`
- 日线总记录：7,539,062 行，覆盖 2021-01-04 至 2026-12-31
- 公告总记录：4,261,517 行，覆盖 2021-01-01 至 2026-12-31
- 日线信号区间：2021-01-01 至 2026-12-31
- 涨停候选数：{summary['candidate_counts']['limit_up_candidates']:,}

## 固定策略规则

1. 用前一交易日收盘价和板块涨幅阈值识别日线涨停候选。主板按 10%，创业板和科创板按 20%，北交所按 30%，并保留 1.5% 的价格四舍五入容差。
2. 当日成交额至少 1,000 万元，前 20 个交易日平均成交额至少 1,000 万元，成交量放大倍数至少 1.2，历史样本至少 60 个交易日。
3. t 日收盘形成信号，t+1 日开盘执行。t+1 日最低价触及开盘价下方 5% 时按 -5% 退出，否则按 t+1 日收盘退出，交易成本统一扣除 15 bp。
4. 公告风险词包括预亏、减持、问询、诉讼、处罚、退市、违规、商誉、担保、质押、风险、警示等。公告正向词只用于记录，不参与默认风险过滤排序。

## 最新可用信号日

信号日为 `{latest.signal_date.iloc[0] if len(latest) else '无'}`。以下是公告风险过滤后的前 5 只候选，结果只用于研究演示，不构成投资建议。

| 排名 | 代码 | 收盘价 | 量比 | 近5日公告 | 近5日风险词 | 近5日正向词 |
|---:|---|---:|---:|---:|---:|---:|
""" + "\n".join(
    f"| {int(r.rank_in_day)} | {r.symbol} | {r.close:.2f} | {r.volume_ratio:.2f} | {int(r.ann_count_5d)} | {int(r.risk_count_5d)} | {int(r.positive_count_5d)} |"
    for r in latest.itertuples()
) + """

## 图表

![测试期比较](../charts/news_daily_strategy_comparison.png)

![非复利累计收益](../charts/news_daily_cumulative_noncompounded.png)

## 代码和结果

- `news_daily_backtest.py` 负责 DuckDB 流式回测和未来信息防护
- `news_daily_results/news_daily_trades.csv` 是逐笔结果
- `news_daily_results/latest_news_selection.csv` 是最新信号日候选
- `news_daily_results/news_daily_period_metrics.csv` 是全样本和测试期统计

## 限制

当前版本使用公告标题这一类可直接按 `symbol` 对齐的数据。快讯和新闻标题没有股票代码，后续若加入，需要用证券主表名称和代码做实体匹配，并额外评估同名词、媒体重复和一条新闻涉及多只股票造成的误配。当前仍未使用分钟线，因此开盘成交、封板排队和止损顺序只是日线近似。
"""
(ROOT / "news_daily_selection_report.md").write_text(report, encoding="utf-8")
print(report[:1200])
