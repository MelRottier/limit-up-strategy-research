from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "minute_experiment_results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)
summary = json.loads((RES / "minute_experiment_summary.json").read_text(encoding="utf-8"))
grid = pd.read_csv(RES / "minute_locked_parameter_evaluation.csv")
bench = pd.read_csv(RES / "minute_benchmarks.csv")
execution = pd.read_parquet(RES / "minute_execution.parquet")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(11, 5))
if not bench.empty and "avg_return" in bench:
    b = bench.dropna(subset=["avg_return"]).copy()
    # 候选池等权是未扣分钟执行成本的日线参考，单独保留在 CSV，图中避免与可执行基准共用尺度。
    plot_b = b[b.benchmark != "limitup_pool_equal_weight"].copy()
    ax.bar(plot_b.benchmark, plot_b.avg_return * 100, color="#4e79a7")
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_ylabel("平均收益（%）")
    ax.set_title("分钟线执行口径与可执行基准比较")
    ax.tick_params(axis="x", rotation=30)
    for i, v in enumerate(plot_b.avg_return * 100): ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom" if v >= 0 else "top")
fig.tight_layout()
fig.savefig(CHARTS / "minute_benchmark_comparison.png", dpi=180)
plt.close(fig)

test_grid = pd.read_csv(RES / "minute_test_parameter_perturbation.csv")
fig, ax = plt.subplots(figsize=(10, 5))
if not test_grid.empty:
    piv = test_grid.groupby("window", as_index=False).avg_return.mean()
    ax.plot(piv.window, piv.avg_return * 100, marker="o")
    ax.set_xlabel("成交量均值窗口")
    ax.set_ylabel("测试期平均收益（%）")
    ax.set_title("测试窗口参数扰动，未用于重新选择参数")
fig.tight_layout()
fig.savefig(CHARTS / "minute_parameter_perturbation.png", dpi=180)
plt.close(fig)

# 成交状态图，把可成交、开盘封板和止损无法成交分开，避免把无法成交收益当作真实成交收益。
fig, ax = plt.subplots(figsize=(9, 5))
entry_counts = execution.entry_status.value_counts()
labels = ["filled", "open_locked_limit_up", "no_regular_bars"]
vals = [int(entry_counts.get(k, 0)) for k in labels]
bars = ax.bar(labels, vals, color=["#59a14f", "#e15759", "#bab0ab"])
ax.set_ylabel("记录数")
ax.set_title("分钟执行状态")
ax.tick_params(axis="x", rotation=20)
for bar, val in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,}", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(CHARTS / "minute_execution_status.png", dpi=180)
plt.close(fig)

best = summary["best_train_parameters"]
locked = grid[grid.split.isin(["train", "validation", "test"])]
lines = [
    "# 分钟线成交重建与样本外实验报告",
    "",
    "## 实验状态",
    "",
    "本实验先用日线涨停、量能和公告风险过滤生成信号，再用夸克分钟线分片重建次日交易执行。公告只允许在 ann_date < signal_date 时进入信号。完整分钟线目录已保存到夸克云端，本地执行副本为 2021–2026 年。",
    "",
    f"- 分钟执行记录：{summary['execution_rows']:,} 条",
    f"- 09:25 集合竞价记录缺失率：{summary['auction_unavailable_rate']:.2%}",
    f"- 开盘封板无法成交率：{summary['open_locked_rate']:.2%}",
    f"- 触发止损后仍无法成交比例：{summary['stop_unfilled_rate_among_triggers']:.2%}",
    f"- 新闻风险过滤后的候选/执行记录：{summary['candidate_rows_after_news_filter']:,}（模式：{summary['news_mode']}）",
    "",
    "## 训练期选择的参数",
    "",
    f"窗口 {best['window']} 日，量比阈值 {best['ratio']}，成交额阈值 {best['amount_threshold']:,.0f} 元，每日最多 {best['max_positions']} 只，成本模型 `{best['cost_model']}`。参数只在训练窗口排序，验证和测试不重新选择。",
    "",
    "| 区间 | 交易笔数 | 平均收益 | 中位数收益 | 胜率 | 无法成交率 |",
    "|---|---:|---:|---:|---:|---:|",
]
for _, r in locked.iterrows():
    lines.append(f"| {r['split']} | {int(r['trades'])} | {r['avg_return']*100:.3f}% | {r['median_return']*100:.3f}% | {r['win_rate']*100:.2f}% | {r['unfilled_rate']*100:.2f}% |")
lines += [
    "",
    "## 成交重建规则",
    "",
    "1. 有 09:25 记录时使用集合竞价成交价。数据集多数分片从 09:30 开始，缺少 09:25 记录的日期标记为 unavailable_09_25，并使用 09:30 首根分钟开盘价作为保守可成交近似。",
    "2. 首 3 根分钟在涨停价附近保持高低收不变时，标记为 open_locked_limit_up，整笔交易按无法成交处理，收益记为 0。",
    "3. 盘中最低价首次触及开仓价下方 5% 时按分钟顺序处理。若该分钟开盘已跳过止损价，按更差的开盘价成交。若整根分钟锁在跌停附近，则标记 unfilled_limit_down，保守留到收盘。",
    "4. 冲击成本按成交额分低、中、高流动性层级，分别校准买入和卖出方向乘数，并用前 5 分钟成交额参与率构造盘口深度代理。成本模型只在训练期排序，验证和测试锁定。当前数据不含逐笔委托和十档盘口，因此这不是实际盘口深度校准。",
    "",
    "## 基准与参数扰动",
    "",
    "基准包括沪深 300、中证 1000、中证 2000、全市场日线等权、涨停候选池等权、随机涨停样本和去量能筛选策略。涨停候选池等权只作为未扣分钟执行成本的日线参考，不能当作可成交组合。参数扰动覆盖 10/20/40 日均值、量比 1.0/1.2/1.5、成交额 500/1000/2000 万元、每日持仓 3/5/10 只。测试期只展示扰动结果，不用它重新选参。",
    "",
    "![基准比较](../charts/minute_benchmark_comparison.png)",
    "",
    "![参数扰动](../charts/minute_parameter_perturbation.png)",
    "",
    "![执行状态](../charts/minute_execution_status.png)",
    "",
    "## 限制",
    "",
    "本地磁盘无法同时容纳完整 2011–2026 分钟线和现有研究文件，因此完整分片保存在夸克云端，本地只保留 2021–2026 执行副本。分钟文件没有 09:25 记录，集合竞价成交价无法被真实观测，本次全部标记 unavailable_09_25，并用 09:30 首根开盘价作保守近似。盘口深度同样是成交额代理。",
]
(ROOT / "minute_execution_report.md").write_text("\n".join(lines), encoding="utf-8")
