from xgboost import XGBClassifier

def get_model():
    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        objective="binary:logistic",   # use multiclass if needed
        eval_metric="logloss",
        use_label_encoder=False
    )

    return model

print("hello world")