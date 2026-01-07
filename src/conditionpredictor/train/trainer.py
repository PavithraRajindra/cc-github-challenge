#8.Wrong Library 
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

def train_and_evaluate(model, X_train, X_test, y_train, y_test):
    # 9. No train() use fit()
    model.fit(X_train, y_train)

    # 10. Wrong spelling of x_test
    y_pred = model.predict(X_test)


    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    
    #11.wrong order of test and pred 
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # 12. wrong spelling ,corrected:score not scores
    importance = model.get_booster().get_score(importance_type='gain')
    
    print("\nFeature Importance:", importance)
