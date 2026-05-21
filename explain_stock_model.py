import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular
from sklearn.inspection import permutation_importance
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from utils import load_and_prepare_data, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET

OUTPUTS_DIR = Path(__file__).parent / 'outputs'
OUTPUTS_DIR.mkdir(exist_ok=True)

# ======================
# Load Data and Model
# ======================

df = load_and_prepare_data()

# Use the same time-based split as train_stock_model.py
df_sorted = df.sort_values('Date')
split = int(len(df_sorted) * 0.8)
train_df, test_df = df_sorted.iloc[:split], df_sorted.iloc[split:]

features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
X_train, y_train = train_df[features], train_df[TARGET]
X_test,  y_test  = test_df[features],  test_df[TARGET]

model_path = OUTPUTS_DIR / 'best_model.joblib'
if not model_path.exists():
    raise FileNotFoundError(
        f"No saved model at {model_path}. Run train_stock_model.py first."
    )

best_model = joblib.load(model_path)
print(f"Loaded model: {type(best_model[-1]).__name__}")

# Transform features through all preprocessing steps (excluding the final estimator)
preprocessor_steps = best_model[:-1]
clf = best_model[-1]

X_train_t = preprocessor_steps.transform(X_train)
X_test_t  = preprocessor_steps.transform(X_test)

# Reconstruct feature names after one-hot encoding
cat_enc = (preprocessor_steps
           .named_steps['columntransformer']
           .named_transformers_['cat']
           .named_steps['onehotencoder'])
feature_names = NUMERIC_FEATURES + cat_enc.get_feature_names_out(CATEGORICAL_FEATURES).tolist()

# Random sample for SHAP / LIME (keeps runtime reasonable)
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(X_test_t), size=min(1000, len(X_test_t)), replace=False)
X_shap  = X_test_t[sample_idx]
y_shap  = y_test.values[sample_idx]

# ======================
# 1. SHAP Analysis
# ======================

print("\nRunning SHAP analysis...")

if hasattr(clf, 'feature_importances_'):
    # TreeExplainer is exact and fast for gradient boosting / random forests
    explainer    = shap.TreeExplainer(clf)
    shap_values  = explainer.shap_values(X_shap)
    # RandomForest returns [class0_vals, class1_vals]; XGBoost returns a single array
    sv           = shap_values[1] if isinstance(shap_values, list) else shap_values
    expected_val = (explainer.expected_value[1]
                   if isinstance(explainer.expected_value, (list, np.ndarray))
                   else explainer.expected_value)
else:
    background   = shap.sample(pd.DataFrame(X_train_t, columns=feature_names), 100)
    explainer    = shap.KernelExplainer(clf.predict_proba, background)
    shap_values  = explainer.shap_values(X_shap[:200])
    sv           = shap_values[1] if isinstance(shap_values, list) else shap_values
    expected_val = (explainer.expected_value[1]
                   if isinstance(explainer.expected_value, (list, np.ndarray))
                   else explainer.expected_value)

# Global summary plot
plt.figure(figsize=(10, 7))
shap.summary_plot(sv, X_shap, feature_names=feature_names, show=False, max_display=15)
plt.title('SHAP Feature Importance (Top 15)')
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: outputs/shap_summary.png")

# Local force plot for a single instance
plt.figure(figsize=(16, 3))
shap.force_plot(
    expected_val, sv[0],
    pd.Series(X_shap[0], index=feature_names),
    matplotlib=True, show=False
)
plt.title('SHAP Force Plot — Instance 0', pad=20)
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'shap_force_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: outputs/shap_force_plot.png")

# ======================
# 2. LIME Analysis
# ======================

print("\nRunning LIME analysis...")

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    X_train_t,
    feature_names=feature_names,
    class_names=['Down', 'Up'],
    mode='classification'
)

y_pred_sample = clf.predict(X_shap)
correct_idx   = np.where(y_pred_sample == y_shap)[0][:2]
wrong_idx     = np.where(y_pred_sample != y_shap)[0][:2]

for i, idx in enumerate(np.concatenate([correct_idx, wrong_idx])):
    label = 'correct' if idx in correct_idx else 'wrong'
    exp   = lime_explainer.explain_instance(X_shap[idx], clf.predict_proba, num_features=8)
    fig   = exp.as_pyplot_figure()
    fig.suptitle(f'LIME — {label.capitalize()} Prediction (instance {idx})', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f'lime_{i}_{label}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: outputs/lime_{i}_{label}.png")

# ======================
# 3. Permutation Importance
# ======================

print("\nRunning permutation importance (on test set)...")

perm_result = permutation_importance(
    clf, X_test_t, y_test.values,
    n_repeats=10, random_state=42, scoring='f1'
)

importance_df = (
    pd.DataFrame({'Importance': perm_result.importances_mean,
                  'Std': perm_result.importances_std},
                 index=feature_names)
    .sort_values('Importance', ascending=False)
)

top15 = importance_df.head(15).sort_values('Importance')
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top15.index, top15['Importance'], xerr=top15['Std'],
        color='steelblue', alpha=0.8, capsize=4, edgecolor='white')
ax.set_title('Top 15 Features — Permutation Importance (Test Set)')
ax.set_xlabel('Mean Decrease in F1')
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'permutation_importance.png', dpi=150)
plt.close()
print("  Saved: outputs/permutation_importance.png")

# ======================
# 4. Generate Markdown Report
# ======================

print("\nGenerating explainability report...")

top5 = importance_df.index[:5].tolist()
shap_df = pd.DataFrame(sv[:, :len(NUMERIC_FEATURES)], columns=NUMERIC_FEATURES)
shap_df['Actual'] = y_shap
class_shap = shap_df.groupby('Actual')[NUMERIC_FEATURES[:5]].mean()
class_shap.index = class_shap.index.map({0: 'Down', 1: 'Up'})

report = f"""# Model Explainability Report

## Best Model
`{type(clf).__name__}`

## Top 5 Features by Permutation Importance
{importance_df.head(5)[['Importance', 'Std']].round(4).to_markdown()}

## Mean SHAP Values by Class (Numeric Features)
{class_shap.round(4).to_markdown()}

## Key Insights
1. **Most predictive features**: {', '.join(top5[:3])}
2. **Overnight gap** (`open_gap`) captures the pre-market sentiment signal most directly.
3. **RSI and MA ratios** confirm momentum-driven short-term price behavior.
4. **Suggestion**: Adding earnings-date flags and sector/industry labels could further lift performance.

## Output Files
| File | Description |
|------|-------------|
| `shap_summary.png` | Global SHAP feature importance |
| `shap_force_plot.png` | Local explanation for a single prediction |
| `lime_*.png` | LIME explanations for correct and incorrect cases |
| `permutation_importance.png` | Model-agnostic feature importance on test set |
"""

report_path = OUTPUTS_DIR / 'explainability_report.md'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)

print(f"  Saved: {report_path}")
print("\nExplainability analysis complete.")
