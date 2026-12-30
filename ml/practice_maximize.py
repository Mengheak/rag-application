models = [
    {"name": "Model A", "accuracy": 85},
    {"name": "Model B", "accuracy": 92},
    {"name": "Model C", "accuracy": 78},
    {"name": "Model D", "accuracy": 92},
    {"name": "Model E", "accuracy": 89}
]

def find_best_model(models):
    best_model = None
    accuracy = float("-inf")

    for model in models:
        if model["accuracy"] > accuracy:
            best_model = model
            accuracy = model["accuracy"]
    return best_model



def find_worst_model(models):
    accuracy = float("inf")
    worst_model = None
    for model in models:
        if model["accuracy"] < accuracy:
            worst_model = model
            accuracy = model["accuracy"]
    return worst_model


def find_last_best_model(models):
    best_model = None
    accuracy = float("-inf")

    for model in models:
        if model["accuracy"] >= accuracy:
            best_model = model
            accuracy = model["accuracy"]
    return best_model

if __name__ == "__main__":
    print(find_best_model(models))
    print(find_worst_model(models))
    print(find_last_best_model(models))