import pandas as pd
from sklearn.model_selection import train_test_split 

def load_and_split_data():
    df = pd.read_csv('../data/data.csv')

    X = df.drop(columns=['Engine Condition'])
    y = df['Engine Condition']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,          # 20% test
        random_state=42,
        stratify=y              # IMPORTANT for imbalance
    )

    return X_train, X_test, y_train, y_test