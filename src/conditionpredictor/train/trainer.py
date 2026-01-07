from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def train_and_evaluate(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    # Probability-based prediction
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.3).astype(int)  # LOWER threshold

    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_proba))

    # Critical metric for your problem
    fn = ((y_test == 1) & (y_pred == 0)).sum()
    print(f"FALSE NEGATIVES (missed failures): {fn}")

    # Feature importance (XGBoost only)
    if hasattr(model, "get_booster"):
        importance = model.get_booster().get_score(importance_type='gain')
        print("\nFeature Importance:", importance)