import math

dataset = [
    {"features": [1, 2], "label": "A"},
    {"features": [2, 3], "label": "A"},
    {"features": [3, 2], "label": "A"},

    {"features": [7, 8], "label": "B"},
    {"features": [8, 9], "label": "B"},
    {"features": [9, 8], "label": "B"}
]

new_point = [2, 2]

def euclidean_distance(point_a, point_b):
    if len(point_a) != len(point_b):
        raise ValueError("Points must have the same number of features")
    return math.sqrt((point_a[0] - point_b[0]) ** 2 + (point_a[1] - point_b[1]) ** 2)

def predict_nearest(dataset, new_point):
    if not dataset:
        raise ValueError("Dataset must not be empty")

    smallest_distance = float("inf")

    predicted_label = None

    for sample in dataset:
        distance = euclidean_distance(sample["features"], new_point)

        if distance < smallest_distance:
            smallest_distance = distance
            predicted_label = sample["label"]

    return predicted_label

if __name__ == "__main__":
    print(predict_nearest(dataset, new_point))
    print(predict_nearest(dataset, [8, 8]))