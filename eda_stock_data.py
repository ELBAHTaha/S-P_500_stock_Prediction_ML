import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

from utils import load_and_prepare_data, DATA_PATH, TARGET

OUTPUTS_DIR = Path(__file__).parent / 'outputs'
OUTPUTS_DIR.mkdir(exist_ok=True)

# ======================
# 1. Data Loading
# ======================

df_raw = pd.read_csv(DATA_PATH, parse_dates=['Date'])
df = load_and_prepare_data()
df['Movement_Label'] = df[TARGET].map({1: 'Up', 0: 'Down'})

print(f"Raw dataset shape : {df_raw.shape}")
print(f"Date range        : {df_raw['Date'].min().date()} → {df_raw['Date'].max().date()}")
print(f"Unique stocks     : {df_raw['Name'].nunique()}")

# ======================
# 2. Missing Value Analysis
# ======================

missing = df_raw.isnull().sum()
missing = missing[missing > 0]
print("\nMissing values per column:")
print(missing.to_string() if not missing.empty else "  None")

# ======================
# 3. Summary Statistics
# ======================

print("\nSummary Statistics:")
print(df_raw[['Open', 'High', 'Low', 'Close', 'Volume']].describe().round(2))

# ======================
# 4. Class Distribution
# ======================

movement_pct = df['Movement_Label'].value_counts(normalize=True) * 100
print(f"\nClass balance — Up: {movement_pct.get('Up', 0):.1f}%  Down: {movement_pct.get('Down', 0):.1f}%")

fig, ax = plt.subplots(figsize=(5, 4))
colors = {'Up': '#2ecc71', 'Down': '#e74c3c'}
bars = ax.bar(movement_pct.index, movement_pct.values,
              color=[colors[k] for k in movement_pct.index], alpha=0.85, edgecolor='white')
ax.bar_label(bars, fmt='%.1f%%', padding=3)
ax.set_title('Class Distribution: Up vs Down')
ax.set_ylabel('Percentage (%)')
ax.set_ylim(0, 70)
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'class_distribution.png', dpi=150)
plt.close()

# ======================
# 5. Price and Volume Distributions
# ======================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.histplot(df_raw['Close'], kde=True, ax=axes[0], color='steelblue', bins=60)
axes[0].set_title('Distribution of Close Prices')
axes[0].set_xlabel('Close Price ($)')

sns.boxplot(data=df_raw, y='Volume', ax=axes[1], color='salmon',
            flierprops=dict(marker='.', markersize=2))
axes[1].set_title('Trading Volume Distribution')
axes[1].set_ylabel('Volume')

plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'price_volume_distributions.png', dpi=150)
plt.close()

# ======================
# 6. Correlation Heatmap
# ======================

corr = df_raw[['Open', 'High', 'Low', 'Close', 'Volume']].corr()
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1,
            ax=ax, linewidths=0.5)
ax.set_title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'correlation_heatmap.png', dpi=150)
plt.close()

# ======================
# 7. Top Traded Stocks
# ======================

top_stocks = df_raw['Name'].value_counts().head(20)
fig, ax = plt.subplots(figsize=(10, 5))
top_stocks.plot(kind='bar', ax=ax, color='steelblue', alpha=0.85, edgecolor='white')
ax.set_title('Top 20 Most Traded Stocks (by number of trading days)')
ax.set_xlabel('Stock Symbol')
ax.set_ylabel('Trading Days')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'top_traded_stocks.png', dpi=150)
plt.close()

# ======================
# 8. Engineered Feature Distributions by Class
# ======================

eng_features = [
    ('open_gap',     'Overnight Gap'),
    ('rsi_14',       'RSI-14'),
    ('bb_position',  'Bollinger Band %B'),
    ('volatility_5', '5-Day Volatility'),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, (feat, label) in zip(axes.flatten(), eng_features):
    for cls, color in [('Up', '#2ecc71'), ('Down', '#e74c3c')]:
        sns.kdeplot(df.loc[df['Movement_Label'] == cls, feat],
                    ax=ax, label=cls, color=color, fill=True, alpha=0.3)
    ax.set_title(label)
    ax.set_xlabel(feat)
    ax.legend()

plt.suptitle('Engineered Feature Distributions by Movement Direction', fontsize=13)
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'feature_distributions_by_class.png', dpi=150)
plt.close()

# ======================
# 9. Time-Series Trends — Selected Stocks
# ======================

selected = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
fig, ax = plt.subplots(figsize=(14, 6))
for stock in selected:
    data = df_raw[df_raw['Name'] == stock]
    ax.plot(data['Date'], data['Close'], label=stock, alpha=0.85)
ax.set_title('Close Price Trends — Selected Stocks')
ax.set_xlabel('Date')
ax.set_ylabel('Close Price ($)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'price_trends.png', dpi=150)
plt.close()

# Rolling mean and Bollinger Bands for AAPL
aapl = df_raw[df_raw['Name'] == 'AAPL'].set_index('Date').sort_index()
roll_mean = aapl['Close'].rolling(30).mean()
roll_std  = aapl['Close'].rolling(30).std()

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(aapl.index, aapl['Close'], label='Daily Close', alpha=0.5, linewidth=0.8)
ax.plot(roll_mean.index, roll_mean, label='30-Day MA', color='red', linewidth=1.5)
ax.fill_between(roll_mean.index,
                roll_mean - 2 * roll_std,
                roll_mean + 2 * roll_std,
                alpha=0.15, color='red', label='±2σ Bollinger Band')
ax.set_title('AAPL — 30-Day Rolling Mean & Bollinger Bands')
ax.set_xlabel('Date')
ax.set_ylabel('Price ($)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'aapl_rolling_stats.png', dpi=150)
plt.close()

print(f"\nAll {len(list(OUTPUTS_DIR.glob('*.png')))} plots saved to outputs/")
