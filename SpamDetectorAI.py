import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import Perceptron as SkPerceptron
from sklearn.decomposition import PCA

csv_path = "./emails_spam.csv"
df = pd.read_csv(csv_path)
print("Dataset loaded successfully!")
df.head()

X = df[["n_links", "suspicious_words", "has_attachment", "unknown_domain"]].values.astype(float)
y = df["spam"].values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.35, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

def sign(x):
    return 1 if x > 0 else -1

class PerceptronScratch:
    def __init__(self, lr=0.1, epochs=50, shuffle=True):
        self.lr = lr
        self.epochs = epochs
        self.shuffle = shuffle
        self.w = None
        self.b = 0.0
        self.loss_history_ = []

    def _prepare_labels(self, y):
        return np.where(y == 1, 1, -1)

    def fit(self, X, y):
        y_bin = self._prepare_labels(y)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        rng = np.random.default_rng(42)

        for _ in range(self.epochs):
            indices = np.arange(n_samples)
            if self.shuffle:
                rng.shuffle(indices)

            errors = 0
            for i in indices:
                activation = np.dot(self.w, X[i]) + self.b
                y_pred = sign(activation)
                if y_pred != y_bin[i]:
                    update = self.lr * y_bin[i]
                    self.w += update * X[i]
                    self.b += update
                    errors += 1
            self.loss_history_.append(errors)
        return self

    def predict(self, X):
        activ = X @ self.w + self.b
        y_hat = np.where(activ > 0, 1, -1)
        return np.where(y_hat == 1, 1, 0)

perc = PerceptronScratch(lr=0.1, epochs=60)
perc.fit(X_train_s, y_train)

y_pred_train = perc.predict(X_train_s)
y_pred_test = perc.predict(X_test_s)

print("Scratch Perceptron — training accuracy:", round(accuracy_score(y_train, y_pred_train), 3))
print("Scratch Perceptron — test accuracy:", round(accuracy_score(y_test, y_pred_test), 3))

print("\nConfusion matrix (test):")
print(confusion_matrix(y_test, y_pred_test))
print("\nClassification report (test):")
print(classification_report(y_test, y_pred_test, digits=3))

plt.figure()
plt.plot(perc.loss_history_, marker='o')
plt.xlabel("Epoch")
plt.ylabel("Number of errors")
plt.title("Scratch Perceptron (NumPy) — errors per epoch")
plt.show()

sk_perc = SkPerceptron(alpha=0.0001, max_iter=1000, tol=1e-3, random_state=42)
sk_perc.fit(X_train_s, y_train)

y_pred_sk = sk_perc.predict(X_test_s)

print("Sklearn Perceptron — test accuracy:", round(accuracy_score(y_test, y_pred_sk), 3))
print("\nConfusion matrix (test):")
print(confusion_matrix(y_test, y_pred_sk))
print("\nClassification report (test):")
print(classification_report(y_test, y_pred_sk, digits=3))

pca = PCA(n_components=2, random_state=42)
X_train_2d = pca.fit_transform(X_train_s)
X_test_2d = pca.transform(X_test_s)

sk_perc_2d = SkPerceptron(max_iter=1000, tol=1e-3, random_state=42)
sk_perc_2d.fit(X_train_2d, y_train)

x_min, x_max = X_train_2d[:,0].min() - 1, X_train_2d[:,0].max() + 1
y_min, y_max = X_train_2d[:,1].min() - 1, X_train_2d[:,1].max() + 1

xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

grid = np.c_[xx.ravel(), yy.ravel()]
Z = sk_perc_2d.predict(grid).reshape(xx.shape)

plt.figure()
plt.contourf(xx, yy, Z, alpha=0.2)
plt.scatter(X_train_2d[:,0], X_train_2d[:,1], marker='o', label="Train")
plt.scatter(X_test_2d[:,0], X_test_2d[:,1], marker='s', label="Test")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Sklearn Perceptron in 2D PCA space")
plt.legend()
plt.show()
