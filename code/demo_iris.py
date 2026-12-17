import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/iris.csv")
X = df[["dai_dai", "rong_dai", "dai_canh", "rong_canh"]].to_numpy()
y = df["nhan"].to_numpy()
target_names = ["setosa", "versicolor", "virginica"]

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

sc = StandardScaler().fit(X_tr)
X_tr_s = sc.transform(X_tr)
X_te_s = sc.transform(X_te)

knn_raw = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
knn_scaled = KNeighborsClassifier(n_neighbors=5).fit(X_tr_s, y_tr)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0).fit(X_tr_s, y_tr)

for name, model, X_eval in [
    ("k-NN (k=5, chua chuan hoa)", knn_raw, X_te),
    ("k-NN (k=5, co chuan hoa)", knn_scaled, X_te_s),
    ("MLP (16, 8 - co chuan hoa)", mlp, X_te_s),
]:
    pred = model.predict(X_eval)
    print(f"\n=== {name} ===")
    print("Accuracy:", round(accuracy_score(y_te, pred), 3))
    print("Ma tran nham lan:\n", confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, target_names=target_names))

print("=== Kiem tra cheo 5 phan ===")
for name, clf in [
    ("k-NN (k=5)", KNeighborsClassifier(n_neighbors=5)),
    ("MLP (16, 8)", MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)),
]:
    pipe = make_pipeline(StandardScaler(), clf)
    scores = cross_val_score(pipe, X, y, cv=5)
    print(f"{name:12s}: mean={scores.mean():.3f} | std={scores.std():.3f}")
