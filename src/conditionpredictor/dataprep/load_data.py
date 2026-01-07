import pandas as pd
from sklearn.model_selection import train_test_split 

def load_and_split_data():
    # 1. Load the dataset
    df = pd.read_table('../data/data.csv', delimiter=',') 

    # 2. Define Features (X) and Target (y)
    X = df.drop(columns=['Engine Condition']) 
    y = df['Engine Condition'] 

    # 3. Split the data
    y_train, y_test, X_train, X_test = train_test_split(
        y, X, test_size=0.8
    )

    return X_train, X_test, y_train, y_test
