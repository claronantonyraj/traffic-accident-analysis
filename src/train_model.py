import xgboost as xgb
import joblib
from preprocessing import load_data, preprocess_data

def train(file_path):
    X_train, X_test, y_train, y_test = preprocess_data(load_data(file_path))
    
    model = xgb.XGBClassifier(
        max_depth=5,
        learning_rate=0.1,
        n_estimators=100,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    joblib.dump(model, 'traffic_model.pkl')
    print("Model trained and saved as traffic_model.pkl")
    
    return model, X_test, y_test