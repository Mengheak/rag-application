import math
from collections import Counter

dataset = [
    {"features": [1, 2], "label": "A"},
    {"features": [2, 3], "label": "A"},
    {"features": [3, 2], "label": "A"},

    {"features": [7, 8], "label": "B"},
    {"features": [8, 9], "label": "B"},
    {"features": [9, 8], "label": "B"}
]

def euclidean_distance(point_a, point_b):
    if len(point_a) != len(point_b):
        raise ValueError(
            "Points must have the same number of features"
        )

    return math.sqrt(
        sum((a - b) ** 2 for a, b in zip(point_a, point_b))
    )


def predict_knn(dataset, new_point, k=3):
    if not dataset:
        raise ValueError("Dataset must not be empty")

    if type(k) is not int or not 1 <= k <= len(dataset):
        raise ValueError("Invalid K value")

    distances = []

    # Step 1: Calculate all distances
    for sample in dataset:
        distance = euclidean_distance(
            sample["features"], new_point
        )

        distances.append((distance, sample["label"]))

    # Step 2: Sort from nearest to farthest
    distances.sort(key=lambda item: item[0])

    # Step 3: Select K nearest neighbors
    neighbors = distances[:k]

    # Step 4: Extract labels
    labels = [label for distance, label in neighbors]

    # Step 5: Majority voting
    votes = Counter(labels)

    return votes.most_common(1)[0][0]


if __name__ == "__main__":
    print(predict_knn(dataset, [2, 2], k=3))
    print(predict_knn(dataset, [8, 8], k=3))