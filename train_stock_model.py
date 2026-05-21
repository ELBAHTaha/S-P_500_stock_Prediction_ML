import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from utils import load_and_prepare_data, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET

np.random.seed(42)

OUTPUTS_DIR = Path(__file__).parent / 'outputs'
OUTPUTS_DIR.mkdir(exist_ok=True)

# ======================
# 1. Data Loading
# ======================

df = load_and_prepare_data()

print(f"Dataset: {len(df):,} samples | {df['Name'].nunique()} stocks")
print(f"Class balance — Up: {df[TARGET].mean():.1%}  Down: {1 - df[TARGET].mean():.1%}")

# ======================
# 2. Preprocessing Pipeline
# ======================

preprocessor = ColumnTransformer([
    ('num', make_pipeline(SimpleImputer(strategy='median'), MinMaxScaler()), NUMERIC_FEATURES),
    ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                          OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
     CATEGORICAL_FEATURES),
])

# ======================
# 3. Model Definitions
# ======================

models = {
    'Logistic Regression': make_pipeline(
        preprocessor,
        LogisticRegression(max_iter=1000, C=0.1)
    ),
    'Random Forest': make_pipeline(
        preprocessor,
        RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    ),
    'XGBoost': make_pipeline(
        preprocessor,
        XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                      random_state=42, eval_metric='logloss')
    ),
    'SVM': make_pipeline(
        preprocessor,
        SVC(kernel='linear', max_iter=1000, probability=True, random_state=42)
    ),
}

# ======================
# 4. Time-Based Train / Test Split
# ======================

# Sort globally by date so the test set is always the most recent 20% of data.
# This prevents training on future information — critical for time-series tasks.
df_sorted = df.sort_values('Date')
split = int(len(df_sorted) * 0.8)
train_df, test_df = df_sorted.iloc[:split], df_sorted.iloc[split:]

X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y_train = train_df[TARGET]
X_test  = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y_test  = test_df[TARGET]

print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}  (time-based split)")

# ======================
# 5. Cross-Validation (TimeSeriesSplit)
# ======================

cv = TimeSeriesSplit(n_splits=3)
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    try:
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
        results[name] = {'Mean F1': scores.mean(), 'Std F1': scores.std()}
        print(f"  CV F1: {scores.mean():.3f} ± {scores.std():.3f}")
    except Exception as e:
        print(f"  Error: {e}")
        results[name] = {'Mean F1': np.nan, 'Std F1': np.nan}

# Model comparison chart
valid = {n: v for n, v in results.items() if not np.isnan(v['Mean F1'])}
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(list(valid.keys()), [v['Mean F1'] for v in valid.values()],
        xerr=[v['Std F1'] for v in valid.values()],
        color='steelblue', alpha=0.8, capsize=5, edgecolor='white')
ax.set_xlabel('F1 Score (TimeSeriesSplit CV)')
ax.set_title('Model Comparison — Cross-Validation F1')
ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'model_comparison.png', dpi=150)
plt.close()
print(f"\nSaved: outputs/model_comparison.png")

# ======================
# 6. Final Evaluation on Test Set
# ======================

best_name = max(results, key=lambda n: results[n]['Mean F1'] if not np.isnan(results[n]['Mean F1']) else -1)
print(f"\nBest model: {best_name}")

best_model = models[best_name]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print("\nTest Set Performance:")
print(classification_report(y_test, y_pred, target_names=['Down', 'Up']))

# Confusion matrix heatmap
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Down', 'Up']); ax.set_yticklabels(['Down', 'Up'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title(f'Confusion Matrix — {best_name}')
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13,
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.tight_layout()
plt.savefig(OUTPUTS_DIR / 'confusion_matrix.png', dpi=150)
plt.close()
print("Saved: outputs/confusion_matrix.png")

# Feature importances (tree-based models only)
if best_name in ('Random Forest', 'XGBoost'):
    clf = best_model[-1]
    cat_enc = (best_model[:-1]
               .named_steps['columntransformer']
               .named_transformers_['cat']
               .named_steps['onehotencoder'])
    all_names = NUMERIC_FEATURES + cat_enc.get_feature_names_out(CATEGORICAL_FEATURES).tolist()

    top_idx = np.argsort(clf.feature_importances_)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([all_names[i] for i in top_idx], clf.feature_importances_[top_idx],
            color='steelblue', alpha=0.8, edgecolor='white')
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'Top 15 Feature Importances — {best_name}')
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / 'feature_importance.png', dpi=150)
    plt.close()
    print("Saved: outputs/feature_importance.png")

# ======================
# 7. Save Best Model
# ======================

model_path = OUTPUTS_DIR / 'best_model.joblib'
joblib.dump(best_model, model_path)
print(f"\nModel saved to {model_path}")
