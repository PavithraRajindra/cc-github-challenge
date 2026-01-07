import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data():
    # Load dataset
    df = pd.read_csv('data.csv')

    # Features and target
    X = df.drop('Engine Condition', axis=1)
    y = df['Engine Condition']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test
