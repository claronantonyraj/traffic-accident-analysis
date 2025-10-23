import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df):
    df = df.dropna(subset=['Severity'])
    df = df.fillna(method='ffill')
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
    
    X = df.drop('Severity', axis=1)
    y = df['Severity']
    
    return train_test_split(X, y, test_size=0.2, random_state=42)