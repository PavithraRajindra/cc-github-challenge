import pandas as pd
from sklearn.model_selection import train_test_split # 1.Wrong Library Name  

def load_and_split_data():
    
    ##2.instead read_table we should use read_csv
    df = pd.read_csv('data.csv') 

   
    X = df.drop(['Engine Condition'],axis=1) ## 3.Add axis=0
    y = df['Engine Condition']  #4.Wrong Spelling 

    # 5. Split the data
    # Wrong x and y label  
    # Order mismatch 
    # no test_ratio instead do test_size
    X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.8)

    return X_train, X_test, y_train, y_test
