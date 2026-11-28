import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def infer_task(target: pd.Series) -> str:
    """Simple heuristic; the user can override it in the app."""
    non_null = target.dropna()
    if not pd.api.types.is_numeric_dtype(non_null):
        return "classification"
    unique_count = non_null.nunique()
    # Numeric labels with a small number of distinct values are often classes.
    if unique_count <= 15:
        return "classification"
    return "regression"


def _make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def analyze_features(
    data: pd.DataFrame,
    target: str,
    feature_columns: list,
    task: str = "classification",
    test_size: float = 0.2,
    n_repeats: int = 8,
) -> dict:
    if target not in data.columns:
        raise ValueError("Target column was not found.")
    if not feature_columns:
        raise ValueError("Select at least one feature column.")
    if task not in {"classification", "regression"}:
        raise ValueError("Task must be classification or regression.")

    working = data[feature_columns + [target]].copy()
    working = working.replace([np.inf, -np.inf], np.nan)
    working = working.dropna(subset=[target])

    if len(working) < 20:
        raise ValueError("At least 20 rows with a non-missing target are recommended.")
    if working[target].nunique() < 2:
        raise ValueError("The target must contain at least two distinct values.")

    X = working[feature_columns].copy()
    y = working[target].copy()

    # Drop entirely empty columns; imputation cannot learn a value from them.
    empty_features = [c for c in X.columns if X[c].isna().all()]
    if empty_features:
        X = X.drop(columns=empty_features)
    if X.shape[1] == 0:
        raise ValueError("All selected feature columns are empty.")

    # Treat booleans as categorical for a predictable encoding experience.
    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype(str)

    stratify = None
    if task == "classification":
        counts = y.value_counts()
        if counts.min() < 2:
            raise ValueError(
                "Each target class needs at least two rows for a stratified split. "
                "Add more examples or combine very rare classes."
            )
        stratify = y

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )
    except ValueError as exc:
        raise ValueError(f"Could not split the data: {exc}") from exc

    preprocessor = _make_preprocessor(X)
    if task == "classification":
        model = RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced_subsample",
            n_jobs=-1, min_samples_leaf=1
        )
        scoring = "f1_weighted"
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError("Regression requires a numeric target column.")
        model = RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1, min_samples_leaf=1
        )
        scoring = "r2"

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    if task == "classification":
        metrics = {
            "Accuracy": f"{accuracy_score(y_test, predictions):.4f}",
            "Weighted F1": f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}",
        }
    else:
        metrics = {
            "R²": f"{r2_score(y_test, predictions):.4f}",
            "MAE": f"{mean_absolute_error(y_test, predictions):.4f}",
        }

    # Permutation importance is computed on the original, unencoded columns.
    # This groups all one-hot encoded levels under their source feature.
    permutation = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=n_repeats,
        random_state=42,
        scoring=scoring,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance (mean)": permutation.importances_mean,
        "Importance (std)": permutation.importances_std,
    }).sort_values("Importance (mean)", ascending=False).reset_index(drop=True)

    return {
        "importance": importance,
        "metrics": metrics,
        "model_name": "Random Forest",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "dropped_empty_features": empty_features,
    }
