import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ======================
# 1. Data Loading and Preprocessing
# ======================

# Load dataset
file_path = r'C:\Users\TaHa\Desktop\all_stocks_5yr.csv'
df = pd.read_csv(file_path)

# Convert Date to datetime and create target
df['Date'] = pd.to_datetime(df['Date'])
df['Movement'] = np.where(df['Close'] > df['Open'], 'Up', 'Down')

# Handle missing values
df['Open'] = df['Open'].fillna(df['Open'].median())
df['High'] = df['High'].fillna(df['High'].median())
df['Low'] = df['Low'].fillna(df['Low'].median())

# Feature engineering
df['Price_Change'] = df['Close'] - df['Open']
df['Daily_Return'] = (df['Close'] - df['Open']) / df['Open']

# Encode target
le = LabelEncoder()
df['Movement_Encoded'] = le.fit_transform(df['Movement'])

# Separate features and target
X = df[['Open', 'High', 'Low', 'Close', 'Volume', 'Price_Change', 'Daily_Return', 'Name']]
y = df['Movement_Encoded']

# ======================
# 2. Preprocessing Pipeline
# ======================

numeric_features = ['Open', 'High', 'Low', 'Close', 'Volume', 'Price_Change', 'Daily_Return']
categorical_features = ['Name']

numeric_transformer = make_pipeline(
    SimpleImputer(strategy='median'),
    MinMaxScaler()
)

categorical_transformer = make_pipeline(
    SimpleImputer(strategy='most_frequent'),
    OneHotEncoder(handle_unknown='ignore', sparse_output=False)
)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# ======================
# 3. Model Definition
# ======================

models = {
    'Logistic Regression': make_pipeline(
        preprocessor,
        LogisticRegression(max_iter=1000)
    ),
    'Random Forest': make_pipeline(
        preprocessor,
        RandomForestClassifier(random_state=42)
    ),
    'XGBoost': make_pipeline(
        preprocessor,
        XGBClassifier(random_state=42, eval_metric='logloss')
    ),
    'SVM': make_pipeline(
        preprocessor,
        SVC(random_state=42, kernel='linear', max_iter=500)
    )
}

# ======================
# 4. Train-Test Split
# ======================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print(f"Train set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# ======================
# 5. Model Training and Evaluation
# ======================

results = {}
for name, model in models.items():
    try:
        print(f"\nTraining {name}...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='f1')
        results[name] = {
            'Mean F1': np.mean(cv_scores),
            'Std F1': np.std(cv_scores)
        }
        print(f"{name} completed successfully. F1: {results[name]['Mean F1']:.3f}")
    except Exception as e:
        print(f"Error in {name}: {str(e)}")
        results[name] = {
            'Mean F1': np.nan,
            'Std F1': np.nan
        }

# ======================
# 6. Final Evaluation
# ======================

# Train best model on full training set
best_model_name = max(results, key=lambda x: results[x]['Mean F1'] if not np.isnan(results[x]['Mean F1']) else -1)
print(f"\nBest model: {best_model_name}")

best_model = models[best_model_name]
best_model.fit(X_train, y_train)

# Evaluate on test set
y_pred = best_model.predict(X_test)

print("\nTest Set Performance:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall: {recall_score(y_test, y_pred):.3f}")
print(f"F1 Score: {f1_score(y_test, y_pred):.3f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\n(0 = Down, 1 = Up)")