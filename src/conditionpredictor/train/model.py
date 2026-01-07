import xgboost as xgb_classifier 

def get_model():
    
    
    #6.wrong model , No Regressor use Classifier
    xgb_model = xgb_classifier.XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1,
        max_depth=4,
        eval_metric='logloss'
    )
    return xgb_model
