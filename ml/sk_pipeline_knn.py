from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

X, y = load_iris(return_X_y=True)

# Hold back 20% for the final test. Preserve the species proportions.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

pipeline = Pipeline([
    ("scale", MinMaxScaler()),
    ("knn", KNeighborsClassifier()),
])

search = GridSearchCV(
    estimator=pipeline,
    param_grid={"knn__n_neighbors": [1, 3, 5, 7, 9]},
    cv=5,
    scoring="accuracy",
    refit=True,
)

search.fit(X_train, y_train)

print("Selected k:", search.best_params_["knn__n_neighbors"])
print(f"Mean validation accuracy: {search.best_score_:.1%}")
print(f"Final test accuracy: {search.score(X_test, y_test):.1%}")