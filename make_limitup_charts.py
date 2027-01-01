import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

out = r'D:\秋招投递\charts'
os.makedirs(out, exist_ok=True)
from matplotlib import font_manager
font_manager.fontManager.addfont(r'C:\\WINDOWS\\Fonts\\simhei.ttf')
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

# Annual statistics from full_strategy_results/annual_metrics.csv
years = np.arange(2011, 2027)
trades = np.array([686,1094,1147,1197,1216,1182,1180,1213,1219,1215,1215,1210,1210,1210,1215,1210])
avg = np.array([0.0044,0.0023,0.0064,0.0054,0.0043,0.0053,0.0024,-0.0008,0.0000,-0.0016,0.0031,0.0014,0.0019,-0.0029,-0.0017,0.0028])
median = np.array([0.0044,-0.0015,0.0014,0.0028,-0.0015,0.0007,-0.0015,-0.0015,-0.0074,-0.0106,-0.0095,-0.0123,-0.0098,-0.0170,-0.0198,-0.0033])
win = np.array([0.544,0.478,0.514,0.519,0.475,0.503,0.484,0.418,0.436,0.405,0.428,0.403,0.412,0.389,0.358,0.448])
locked = np.array([0.066,0.123,0.104,0.109,0.106,0.084,0.114,0.124,0.126,0.133,0.133,0.140,0.119,0.136,0.133,0.085])

fig, ax1 = plt.subplots(figsize=(10, 5.4))
ax1.axhline(0, color='#666666', lw=0.8)
ax1.bar(years, avg*100, color=np.where(avg>=0, '#2a9d8f', '#e76f51'), alpha=0.85, label='Average net return')
ax1.plot(years, median*100, color='#264653', marker='o', lw=1.8, ms=3.5, label='Median net return')
ax1.set_ylabel('Return per trade (%)')
ax1.yaxis.set_major_formatter(PercentFormatter())
ax1.set_xticks(years)
ax1.set_xticklabels(years, rotation=45)
ax1.grid(axis='y', alpha=0.25)
ax2 = ax1.twinx()
ax2.plot(years, win*100, color='#457b9d', marker='s', lw=1.8, ms=3.5, label='Win rate')
ax2.plot(years, locked*100, color='#f4a261', marker='^', lw=1.5, ms=3.2, label='Locked-open rate')
ax2.set_ylabel('Rate (%)')
ax2.yaxis.set_major_formatter(PercentFormatter())
ax1.set_title('Annual performance and execution friction')
handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1+handles2, labels1+labels2, loc='upper left', ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(out, 'annual_performance.png'), bbox_inches='tight')
plt.close(fig)

# Train / validation / test
labels = ['Train\n2011–2018', 'Validation\n2019–2022', 'Test\n2023–2026']
split_avg = np.array([0.0037, 0.0007, 0.0015])
split_median = np.array([-0.0015, -0.0101, -0.0130])
split_win = np.array([0.489,0.418,0.402])
split_locked = np.array([0.106,0.133,0.118])
x = np.arange(3)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
width=0.34
axes[0].axhline(0, color='#666666', lw=0.8)
axes[0].bar(x-width/2, split_avg*100, width, label='Average net return', color='#2a9d8f')
axes[0].bar(x+width/2, split_median*100, width, label='Median net return', color='#e76f51')
axes[0].set_xticks(x, labels)
axes[0].set_ylabel('Return per trade (%)')
axes[0].yaxis.set_major_formatter(PercentFormatter())
axes[0].set_title('Return distribution by time split')
axes[0].grid(axis='y', alpha=0.25)
axes[0].legend(frameon=False, fontsize=9)
axes[1].bar(x-width/2, split_win*100, width, label='Win rate', color='#457b9d')
axes[1].bar(x+width/2, split_locked*100, width, label='Locked-open rate', color='#f4a261')
axes[1].set_xticks(x, labels)
axes[1].set_ylabel('Rate (%)')
axes[1].yaxis.set_major_formatter(PercentFormatter())
axes[1].set_title('Win rate and locked-open rate')
axes[1].grid(axis='y', alpha=0.25)
axes[1].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(out, 'split_comparison.png'), bbox_inches='tight')
plt.close(fig)

# Board metrics
boards = ['主板','创业板','科创板','北交所']
board_avg = np.array([0.001765,0.004682,-0.005380,0.007295])
board_med = np.array([-0.001500,-0.006370,-0.032348,-0.051500])
board_win = np.array([0.450956,0.450895,0.369565,0.322581])
board_locked = np.array([0.124333,0.087223,0.126812,0.069892])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
xb=np.arange(len(boards))
axes[0].axhline(0, color='#666666', lw=0.8)
axes[0].bar(xb-width/2, board_avg*100, width, label='Average net return', color='#2a9d8f')
axes[0].bar(xb+width/2, board_med*100, width, label='Median net return', color='#e76f51')
axes[0].set_xticks(xb, boards)
axes[0].set_ylabel('Return per trade (%)')
axes[0].yaxis.set_major_formatter(PercentFormatter())
axes[0].set_title('Performance by board')
axes[0].grid(axis='y', alpha=0.25)
axes[0].legend(frameon=False, fontsize=9)
axes[1].bar(xb-width/2, board_win*100, width, label='Win rate', color='#457b9d')
axes[1].bar(xb+width/2, board_locked*100, width, label='Locked-open rate', color='#f4a261')
axes[1].set_xticks(xb, boards)
axes[1].set_ylabel('Rate (%)')
axes[1].yaxis.set_major_formatter(PercentFormatter())
axes[1].set_title('Execution and win rates by board')
axes[1].grid(axis='y', alpha=0.25)
axes[1].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(out, 'board_performance.png'), bbox_inches='tight')
plt.close(fig)

# Portfolio summary
modes = ['乐观开盘成交','保守排除锁死']
avg_daily = np.array([0.002525190792, 0.006659680551])
max_dd = np.array([-0.725740314329, -0.329470469685])
fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
colors=['#457b9d','#2a9d8f']
axes[0].bar(modes, avg_daily*100, color=colors)
axes[0].set_title('Average daily portfolio return')
axes[0].set_ylabel('Average daily return (%)')
axes[0].yaxis.set_major_formatter(PercentFormatter())
axes[0].grid(axis='y', alpha=0.25)
for i,v in enumerate(avg_daily*100): axes[0].text(i,v+0.03,f'{v:.3f}%',ha='center',fontsize=9)
axes[1].bar(modes, max_dd*100, color=['#e76f51','#f4a261'])
axes[1].set_title('Maximum drawdown')
axes[1].set_ylabel('Drawdown (%)')
axes[1].yaxis.set_major_formatter(PercentFormatter())
axes[1].grid(axis='y', alpha=0.25)
for i,v in enumerate(max_dd*100): axes[1].text(i,v-2.5,f'{v:.1f}%',ha='center',fontsize=9)
fig.suptitle('Portfolio-level risk and return summary', y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(out, 'portfolio_summary.png'), bbox_inches='tight')
plt.close(fig)

print('created', sorted(os.listdir(out)))




