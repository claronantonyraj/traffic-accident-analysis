from train_model import train
from evaluate_model import evaluate_model

if __name__ == "__main__":
    dataset_path = "data/accidents.csv"
    model, X_test, y_test = train(dataset_path)
    evaluate_model("traffic_model.pkl", X_test, y_test)