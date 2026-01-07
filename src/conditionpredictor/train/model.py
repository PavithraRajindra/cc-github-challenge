import xgboost as xgb

def get_model(y_train=None):
    # If y_train is provided, compute class weight
    if y_train is not None:
        pos = y_train.sum()
        neg = len(y_train) - pos
        scale_pos_weight = neg / pos
    else:
        scale_pos_weight = 1

    return xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",          # better for failure detection
        scale_pos_weight=scale_pos_weight,

        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,

        subsample=0.8,
        colsample_bytree=0.8,

        random_state=42,
        n_jobs=-1
    )