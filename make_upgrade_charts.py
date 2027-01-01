from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'data' / 'upgrade_strategy_results'
CHARTS = ROOT / 'charts'
CHARTS.mkdir(exist_ok=True)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False})

cap = pd.read_csv(RESULTS / 'capacity_metrics.csv')
fig, ax1 = plt.subplots(figsize=(9, 5.4))
x = np.arange(len(cap))
labels = [f'{int(v/1e6)}M' for v in cap.capital]
ax1.bar(x - .18, cap.avg_return * 100, .36, label='Mean trade return (%)')
ax1.bar(x + .18, cap.arithmetic_daily * 100, .36, label='Mean daily return (%)')
ax1.axhline(0, color='black', lw=.8)
ax1.set_xticks(x, labels)
ax1.set_ylabel('Return (%)')
ax1.set_title('Capacity constraints and market impact')
ax1.legend(loc='upper left')
ax2 = ax1.twinx()
ax2.plot(x, cap.executable_rate * 100, 'o-', color='#70AD47', label='Executable rate (%)')
ax2.set_ylabel('Executable rate (%)')
ax2.set_ylim(0, 105)
fig.tight_layout()
fig.savefig(CHARTS / 'upgrade_capacity.png', dpi=180)
plt.close(fig)

sens = pd.read_csv(RESULTS / 'parameter_sensitivity.csv')
piv = sens.pivot(index='stop_loss', columns='cost_bp', values='avg_return') * 100
fig, ax = plt.subplots(figsize=(7.5, 5.2))
im = ax.imshow(piv.values, cmap='RdYlGn', vmin=-.2, vmax=.4)
ax.set_xticks(range(len(piv.columns)), [f'{c} bp' for c in piv.columns])
ax.set_yticks(range(len(piv.index)), [f'{int(v*100)}%' for v in piv.index])
ax.set_xlabel('Cost')
ax.set_ylabel('Stop loss')
ax.set_title('Parameter sensitivity: mean trade return (%)')
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f'{piv.iloc[i, j]:.2f}', ha='center', va='center')
fig.colorbar(im, ax=ax, label='%')
fig.tight_layout()
fig.savefig(CHARTS / 'upgrade_sensitivity.png', dpi=180)
plt.close(fig)

roll = pd.read_csv(RESULTS / 'rolling_metrics.csv')
test = roll[roll.window == 'test']
fig, ax1 = plt.subplots(figsize=(10, 5.4))
ax1.plot(test.test_year, test.avg_return * 100, 'o-', label='Mean trade return (%)')
ax1.axhline(0, color='black', lw=.8)
ax1.set_xlabel('Test year')
ax1.set_ylabel('Mean trade return (%)')
ax1.set_title('Rolling out-of-sample test')
ax2 = ax1.twinx()
ax2.plot(test.test_year, test.win_rate * 100, 's--', color='#ED7D31', label='Win rate (%)')
ax2.set_ylabel('Win rate (%)')
ax2.set_ylim(30, 60)
fig.tight_layout()
fig.savefig(CHARTS / 'upgrade_rolling.png', dpi=180)
plt.close(fig)

bench = pd.read_csv(RESULTS / 'benchmark_metrics.csv')
labels = ['Market equal-weight', 'Strategy optimistic', 'Strategy conservative']
rows = [bench.iloc[0], bench[bench.benchmark == 'strategy_optimistic'].iloc[0], bench[bench.benchmark == 'strategy_conservative'].iloc[0]]
fig, ax = plt.subplots(figsize=(8.5, 5.2))
xx = np.arange(3)
ax.bar(xx, [r.avg_daily_return * 100 for r in rows], color=['#A5A5A5', '#4472C4', '#70AD47'])
ax.set_xticks(xx, labels)
ax.set_ylabel('Mean daily return (%)')
ax.set_title('Benchmark comparison')
fig.tight_layout()
fig.savefig(CHARTS / 'upgrade_benchmark.png', dpi=180)
plt.close(fig)

summary = pd.read_json(RESULTS / 'upgrade_summary.json', typ='series')
minute = summary['minute_validation']
fig, ax = plt.subplots(figsize=(8, 4.8))
errs = [minute['median_open_abs_pct'], minute['median_high_abs_pct'], minute['median_low_abs_pct'], minute['median_close_abs_pct']]
ax.bar(['Open', 'High', 'Low', 'Close'], np.array(errs) * 100, color='#5B9BD5')
ax.set_ylabel('Median absolute error (%)')
ax.set_title('Minute vs daily OHLC validation')
fig.tight_layout()
fig.savefig(CHARTS / 'upgrade_minute_validation.png', dpi=180)
plt.close(fig)
