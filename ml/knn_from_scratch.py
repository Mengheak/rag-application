import math
from collections import Counter


class KNN:

    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        if len(X) != len(y):
            raise ValueError("X and y must have equal lengths")

        if not isinstance(self.k, int) or not 1 <= self.k <= len(X):
            raise ValueError("Invalid K value")

        self.X_train = X
        self.y_train = y

        return self

    def euclidean_distance(self, x1, x2):
        return math.dist(x1, x2)

    def predict_one(self, query):
        distances = []

        # 1. Calculate distances
        for i, sample in enumerate(self.X_train):
            distance = self.euclidean_distance(
                query, sample
            )

            distances.append(
                (distance, self.y_train[i])
            )

        # 2. Sort by distance
        distances.sort(key=lambda item: item[0])

        # 3. Select K nearest neighbors
        neighbors = distances[:self.k]

        # 4. Extract labels
        labels = [
            label for distance, label in neighbors
        ]

        # 5. Count votes
        votes = Counter(labels)

        # 6. Return the most common label
        return votes.most_common(1)[0][0]

    def predict(self, X):
        return [
            self.predict_one(query)
            for query in X
        ]