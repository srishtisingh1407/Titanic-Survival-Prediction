# ============================================================
# TITANIC SURVIVAL PREDICTION - FULL ML PIPELINE
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================
def create_output_dir():
    if not os.path.exists("outputs"):
        os.makedirs("outputs")

# ============================================================
# LOAD DATA
# ============================================================
def load_data(file_path):
    data = pd.read_csv(file_path)

    print("First 5 rows of the dataset:")
    print(data.head())

    print("\nDataset information:")
    print(data.info())

    print("\nMissing values:")
    print(data.isnull().sum())

    return data

# ============================================================
# EDA GRAPHS
# ============================================================
def generate_and_save_graphs(df):
    create_output_dir()

    plt.figure()
    df['Survived'].value_counts().plot(kind='bar')
    plt.title("Survival Count")
    plt.savefig("outputs/survival_count.png")
    plt.close()

    plt.figure()
    df.groupby('Sex')['Survived'].mean().plot(kind='bar')
    plt.title("Survival Rate by Gender")
    plt.savefig("outputs/survival_by_gender.png")
    plt.close()

    plt.figure()
    df.groupby('Pclass')['Survived'].mean().plot(kind='bar')
    plt.title("Survival Rate by Passenger Class")
    plt.savefig("outputs/survival_by_class.png")
    plt.close()

    plt.figure()
    plt.hist(df['Age'].dropna(), bins=30)
    plt.title("Age Distribution")
    plt.savefig("outputs/age_distribution.png")
    plt.close()

    plt.figure()
    df.boxplot(column='Fare', by='Survived')
    plt.title("Fare vs Survival")
    plt.suptitle("")
    plt.savefig("outputs/fare_vs_survival.png")
    plt.close()

# ============================================================
# PREPROCESSING
# ============================================================
def preprocess_data(df):
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Fare'].fillna(df['Fare'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

    df['Cabin'] = df['Cabin'].apply(lambda x: 1 if pd.notna(x) else 0)

    df.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)

    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

    scaler = StandardScaler()
    df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.max(), inplace=True)

    print("\nPreprocessed Data Preview:")
    print(df.head())

    return df

# ============================================================
# FEATURE ENGINEERING
# ============================================================
def engineer_features(df):
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    print("\nFeature Engineered Data Preview:")
    print(df.head())

    return df

# ============================================================
# SPLIT DATA
# ============================================================
def split_data(df):
    X = df.drop('Survived', axis=1)
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test

# ============================================================
# TRAIN & EVALUATE MODELS
# ============================================================
def train_and_evaluate(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        print(f"\n{name} Results:")
        print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
        print(f"F1-Score : {f1_score(y_test, y_pred):.4f}")

# ============================================================
# HYPERPARAMETER TUNING
# ============================================================
def tune_random_forest(X_train, y_train):
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring='accuracy'
    )

    grid.fit(X_train, y_train)

    print("\nBest Parameters:", grid.best_params_)
    print("Best CV Accuracy:", grid.best_score_)

    return grid.best_estimator_

# ============================================================
# POST-TRAINING OUTPUTS
# ============================================================
def post_training_outputs(model, X_test, y_test, feature_names):
    y_pred = model.predict(X_test)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar()
    for i in range(len(cm)):
        for j in range(len(cm)):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # ROC Curve
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"ROC AUC Score: {roc_auc:.4f}")

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig("outputs/roc_curve.png")
    plt.close()

    # Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)

    plt.figure(figsize=(8, 6))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.title("Feature Importance (Random Forest)")
    plt.savefig("outputs/feature_importance.png")
    plt.close()

# ============================================================
# MAIN
# ============================================================
def main():
    df = load_data("tested.csv")

    generate_and_save_graphs(df)

    df = preprocess_data(df)
    df = engineer_features(df)

    X_train, X_test, y_train, y_test = split_data(df)

    train_and_evaluate(X_train, X_test, y_train, y_test)

    best_model = tune_random_forest(X_train, y_train)
    y_pred = best_model.predict(X_test)

    print("\nFinal Tuned Model Accuracy:", accuracy_score(y_test, y_pred))

    post_training_outputs(best_model, X_test, y_test, X_train.columns)

# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    main()
