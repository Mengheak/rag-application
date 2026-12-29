X = [1, 2, 3, 4, 5, 6, 7, 8]

y = [15, 25, 35, 45, 55, 65, 75, 85]


def predict(x, weight, bias):
    return weight * x + bias

def validate_inputs(actual, predicted):
    if len(actual) == 0 or len(predicted) == 0:
        raise ValueError("Inputs cannot be empty")

    if len(actual) != len(predicted):
        raise ValueError(
            "Inputs must have the same length"
        )

def calculate_mse(actual, predicted):
    validate_inputs(actual, predicted)

    total_error = 0

    for y, y_hat in zip(actual, predicted):
        error = y - y_hat
        total_error += error ** 2
    return total_error / len(actual)


def calculate_mae(actual, predicted):
    validate_inputs(actual, predicted)
    total_error = 0

    for y, y_hat in zip(actual, predicted):
        error = y - y_hat
        total_error += abs(error)
    return total_error / len(actual)


def train(X, y):
    validate_inputs(X, y)
    best_weight = None
    best_bias = None
    best_loss = float("inf")

    for weight in range(21):
        for bias in range(21):
            predictions = [
                predict(x, weight, bias)
                for x in X
            ]

            loss = calculate_mse(y, predictions)
            if loss < best_loss:
                best_loss = loss
                best_weight = weight
                best_bias = bias


    return best_weight, best_bias, best_loss


weight, bias, loss = train(X, y)

print("Weight:", weight)
print("Bias:", bias)
print("MSE:", loss)

print("Prediction:", predict(9, weight, bias))