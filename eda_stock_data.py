import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
file_path = r'C:\Users\TaHa\Desktop\all_stocks_5yr.csv'
df = pd.read_csv(file_path) # Replace with your dataset path

# Ensure 'Date' is in datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Add target variable: 'Movement' (Up/Down)
df['Movement'] = np.where(df['Close'] > df['Open'], 'Up', 'Down')

## ======================
## 1. Summary Statistics
## ======================

### Numerical Features (Mean, Median, Std, Min, Max, Quartiles)
numerical_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
summary_stats = df[numerical_cols].describe(percentiles=[0.25, 0.5, 0.75])
print("Summary Statistics for Numerical Features:")
print(summary_stats)

### Categorical Features (Frequency distribution of stocks)
stock_freq = df['Name'].value_counts().head(10)  # Top 10 most frequent stocks
print("\nTop 10 Most Traded Stocks:")
print(stock_freq)

# Visualization using seaborn.countplot()
plt.figure(figsize=(12, 6))
sns.countplot(data=df, y='Name', order=df['Name'].value_counts().iloc[:10].index)
plt.title('Top 10 Most Traded Stocks')
plt.xlabel('Count')
plt.ylabel('Stock Symbol')
plt.show()

### Correlation Analysis
corr_matrix = df[['Open', 'High', 'Low', 'Close', 'Volume']].corr()
print("\nCorrelation Matrix:")
print(corr_matrix)

# Heatmap Visualization
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap')
plt.show()

## ==============================
## 2. Exploratory Data Analysis (EDA)
## ==============================

### Feature Distribution
# Histograms & Boxplots for numerical features
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
sns.histplot(df['Close'], kde=True)
plt.title('Distribution of Close Prices')

plt.subplot(1, 2, 2)
sns.boxplot(df['Volume'])
plt.title('Boxplot of Trading Volume')
plt.show()

# Bar chart for stock frequency (Top 20)
plt.figure(figsize=(12, 6))
df['Name'].value_counts().head(20).plot(kind='bar')
plt.title('Top 20 Most Traded Stocks')
plt.xlabel('Stock Symbol')
plt.ylabel('Count')
plt.show()

### Pairwise Relationships
# Scatter plot: Close vs Volume
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Close', y='Volume', alpha=0.5)
plt.title('Close Price vs Trading Volume')
plt.show()

# Pair plots for numerical features (sample 1000 points for better visibility)
sns.pairplot(df[numerical_cols].sample(1000))
plt.suptitle('Pairwise Relationships Between Numerical Features', y=1.02)
plt.show()

### Class Imbalance Check
movement_dist = df['Movement'].value_counts(normalize=True) * 100
print("\nClass Distribution (Up vs Down):")
print(movement_dist)

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Movement')
plt.title('Distribution of Up vs Down Movements')
plt.show()

### Time-Series Trends
# Plot Close price over time for selected stocks (e.g., AAPL, MSFT)
selected_stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
plt.figure(figsize=(14, 8))

for stock in selected_stocks:
    stock_data = df[df['Name'] == stock]
    plt.plot(stock_data['Date'], stock_data['Close'], label=stock)

plt.title('Close Price Trends for Selected Stocks')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.legend()
plt.grid()
plt.show()

# Rolling mean and std (for AAPL as example)
aapl_data = df[df['Name'] == 'AAPL'].set_index('Date')
rolling_mean = aapl_data['Close'].rolling(window=30).mean()
rolling_std = aapl_data['Close'].rolling(window=30).std()

plt.figure(figsize=(14, 6))
plt.plot(aapl_data['Close'], label='Daily Close')
plt.plot(rolling_mean, label='30-Day Rolling Mean', color='red')
plt.plot(rolling_std, label='30-Day Rolling Std', color='green')
plt.title('AAPL Close Price with Rolling Mean & Std')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid()
plt.show()