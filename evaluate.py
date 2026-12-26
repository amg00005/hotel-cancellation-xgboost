"""Evalúa el modelo con un 20 % de reservas que no ha visto al entrenar."""
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from train import get_X_y, get_pipeline

UMBRAL = 0.3

if __name__ == "__main__":
    X, y = get_X_y()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    pipe = get_pipeline().fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    print(f"AUC: {roc_auc_score(y_test, prob):.3f}")
    print(classification_report(y_test, prob >= UMBRAL, digits=2))
