from src.preprocess import preprocess_data
from src.train import train_models
from src.evaluate import evaluate_models


def main():

    data_path = "data/dataset.csv"

    # preprocess
    X_train, X_test, y_train, y_test = preprocess_data(data_path)

    # train models
    models = train_models(X_train, y_train)

    # evaluate models
    results = evaluate_models(models, X_test, y_test)

    print("\nModel Performance:")
    for model, score in results.items():
        print(f"{model}: {score:.2f}")


if __name__ == "__main__":
    main()