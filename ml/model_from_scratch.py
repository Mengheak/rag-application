
# A simple dataset
X = [50, 80, 100, 120, 150]

y = [50000, 80000, 100000, 120000, 150000]

# define a model (scratch)
def predict(x, weight):
    return x * weight

# Define loss function (Mean squared error)
def calculate_mse(actual, predicted):
    total_error = 0

    for y, y_hat in zip(actual, predicted):
        error = y - y_hat
        total_error += error ** 2
    return total_error / len(actual)

if __name__ == '__main__':

    best_weight = None
    best_loss = float('inf')

    for weight in range(0, 2001, 100):
        predictions = [
            predict(x, weight)
            for x in X
        ]
        loss = calculate_mse(y, predictions)
        if loss < best_loss:
            best_weight = weight
            best_loss = loss
    print("Best weight:", best_weight)
    print("Best loss:", best_loss)

    # Perform inference (use the trained model to predict)
    new_house_size = 130
    predicted_price = predict(
        new_house_size,
        best_weight
    )

    print(predicted_price)