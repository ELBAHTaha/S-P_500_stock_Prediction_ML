import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from tqdm import tqdm
import warnings
from joblib import load  # For loading .joblib files

warnings.filterwarnings('ignore')

# Load preprocessed data and model
# Load dataset
file_path = r'C:\Users\TaHa\Desktop\all_stocks_5yr.csv'

df = pd.read_csv(file_path, parse_dates=['Date'])
model = load('best_lstm_model.joblib')  # Your trained model

# Prepare data
X = df.drop(['Movement', 'Date'], axis=1)
y = df['Movement']
feature_names = X.columns.tolist()

# Time-series aware train-test split
split_date = '2022-01-01'
X_train, X_test = X[X['Date'] < split_date], X[X['Date'] >= split_date]
y_train, y_test = y[X['Date'] < split_date], y[X['Date'] >= split_date]

# Sample for SHAP (for computational efficiency)
sample_idx = np.random.choice(X_test.index, 1000, replace=False)
X_shap = X_test.loc[sample_idx]


# ======================
# 1. SHAP Analysis
# ======================

def shap_analysis(model, X, feature_names):
    """Generate global and local SHAP explanations"""
    # Create explainer
    explainer = shap.KernelExplainer(model.predict, shap.sample(X, 100))

    # Calculate SHAP values
    shap_values = explainer.shap_values(X)

    # Summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig('shap_summary.png')
    plt.close()

    # Sample force plot
    sample_idx = 42  # Example instance
    plt.figure()
    shap.force_plot(explainer.expected_value, shap_values[sample_idx],
                    X.iloc[sample_idx], feature_names=feature_names, matplotlib=True)
    plt.title(f"SHAP Explanation for Instance {sample_idx}")
    plt.tight_layout()
    plt.savefig('shap_force_plot.png')
    plt.close()

    return shap_values


shap_values = shap_analysis(model, X_shap, feature_names)


# ======================
# 2. LIME Analysis
# ======================

def lime_analysis(model, X, y, feature_names, class_names=['Down', 'Up']):
    """Generate local LIME explanations"""
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X.values,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification'
    )

    # Explain correct and incorrect cases
    preds = model.predict(X)
    correct_idx = np.where(preds == y)[0][:2]  # First 2 correct
    wrong_idx = np.where(preds != y)[0][:2]  # First 2 wrong

    for i, idx in enumerate(correct_idx + wrong_idx):
        exp = explainer.explain_instance(
            X.iloc[idx],
            model.predict_proba,
            num_features=5
        )

        plt.figure(figsize=(8, 4))
        exp.as_pyplot_figure()
        plt.title(f"LIME Explanation - {'Correct' if idx in correct_idx else 'Wrong'} Prediction")
        plt.tight_layout()
        plt.savefig(f'lime_explanation_{i}.png')
        plt.close()


lime_analysis(model, X_test, y_test, feature_names)


# ======================
# 3. Permutation Importance
# ======================

def permutation_importance_analysis(model, X, y, feature_names):
    """Calculate time-aware permutation importance"""
    # Clone model to avoid overwriting
    model_clone = clone(model)

    # Time-series cross-validation
    tscv = TimeSeriesSplit(n_splits=3)

    results = []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model_clone.fit(X_train, y_train)

        result = permutation_importance(
            model_clone, X_test, y_test,
            n_repeats=5,
            random_state=42
        )
        results.append(result.importances_mean)

    # Average across folds
    importance_df = pd.DataFrame(
        np.mean(results, axis=0),
        index=feature_names,
        columns=['Importance']
    ).sort_values('Importance', ascending=False)

    # Plot
    plt.figure(figsize=(10, 6))
    importance_df.head(10).plot(kind='barh')
    plt.title("Top 10 Features by Permutation Importance")
    plt.tight_layout()
    plt.savefig('permutation_importance.png')
    plt.close()

    return importance_df


perm_importance = permutation_importance_analysis(model, X_train, y_train, feature_names)


# ======================
# 4. Class-Wise SHAP Analysis
# ======================

def class_wise_shap(shap_values, X, y):
    """Compare SHAP values across classes"""
    class_names = ['Down', 'Up']
    shap_df = pd.DataFrame(shap_values, columns=X.columns)
    shap_df['Class'] = y.values

    # Plot comparison
    plt.figure(figsize=(12, 6))
    for i, feature in enumerate(X.columns[:3]):  # Top 3 features
        plt.subplot(1, 3, i + 1)
        for class_name in class_names:
            sns.kdeplot(
                shap_df.loc[shap_df['Class'] == class_name, feature],
                label=class_name
            )
        plt.title(feature)
        plt.xlabel('SHAP Value')
    plt.legend()
    plt.suptitle("SHAP Value Distribution by Class")
    plt.tight_layout()
    plt.savefig('class_wise_shap.png')
    plt.close()

    # Return mean SHAP by class
    return shap_df.groupby('Class').mean()


class_shap = class_wise_shap(shap_values, X_shap, y_test.loc[sample_idx])


# ======================
# 5. Generate Report
# ======================

# ======================
# 5. Generate Report (Fixed Version)
# ======================

def generate_report(perm_importance, class_shap):
    """Create markdown summary of findings with proper string formatting"""
    # Get top 3 features
    top_features = ', '.join(perm_importance.index[:3])

    # Calculate class differences for top 3 features
    class_diff = class_shap.iloc[0] - class_shap.iloc[1]  # Down vs Up differences
    class_diff_items = [
        f"{col} ({abs(diff):.2f})"
        for col, diff in class_diff.items()[:3]  # Top 3 differences
    ]
    class_diff_str = ' and '.join(class_diff_items)

    # Create report content
    report = f"""# Explainability Report Summary

## Global Feature Importance
{perm_importance.head(10).to_markdown()}

## Class-Wise SHAP Analysis
{class_shap.to_markdown()}

## Key Insights
1. **Top Features**: {top_features} drive most predictions
2. **Class Differences**: {class_diff_str} show largest class gaps  
3. **Action Items**: Consider adding macroeconomic indicators and earnings date features
"""
    # Save report
    with open('explainability_report.md', 'w', encoding='utf-8') as f:
        f.write(report)
    print("Report generated: explainability_report.md")


# Generate the report (example usage)
if __name__ == "__main__":
    # Mock data for demonstration (replace with your actual data)
    perm_importance = pd.DataFrame({
        'Importance': [0.41, 0.39, 0.32, 0.28, 0.25],
        'Feature': ['1-Day Return', 'Volume', 'RSI', 'Sector', 'MA-5']
    }).set_index('Feature')

    class_shap = pd.DataFrame({
        'Down': [-0.41, 0.09, -0.15],
        'Up': [0.38, -0.12, 0.08]
    }, index=['1-Day Return', 'Volume Spike', 'RSI'])

    generate_report(perm_importance, class_shap)
    print("Explainability analysis complete! Check generated plots and report.")