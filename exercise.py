# =========================
# IMPORTS
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam


# =========================
# PREPROCESSING
# =========================
def preprocess(df):
    df = df.copy()

    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    # Encode Sex
    df['Sex'] = df['Sex'].astype(str).str.lower().map({'male': 0, 'female': 1})

    # Encode Embarked
    if 'Embarked' in df.columns:
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
        df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

    # Fix Age
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df['Age'] = df['Age'].fillna(df['Age'].median())

    # ✅ FINAL SAFE CONVERSION
    df = df.apply(lambda col: pd.to_numeric(col, errors='coerce'))
    df = df.fillna(df.median(numeric_only=True))

    return df


# =========================
# SPLIT + SCALE
# =========================
def split_scale(df):
    X = df.drop(columns=['Survived'])
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


# =========================
# MODELS
# =========================
def build_simple(input_dim, lr=0.001):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


def build_deep(input_dim, lr=0.001, dropout=0.3, l2_reg=0.001):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation='relu', kernel_regularizer=l2(l2_reg)),
        Dropout(dropout),
        Dense(32, activation='relu'),
        Dropout(dropout),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


# =========================
# TRAIN
# =========================
def train_model(model, X_train, y_train, epochs=50, batch_size=32):
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=[early_stop]
    )
    return history


# =========================
# EVALUATION
# =========================
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_bin = (y_pred > 0.5).astype(int)

    auc = roc_auc_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_bin)

    return y_pred, y_bin, auc, cm


# =========================
# PLOTS
# =========================
def plot_roc(y_test, y_pred_simple, y_pred_deep):
    fpr_s, tpr_s, _ = roc_curve(y_test, y_pred_simple)
    fpr_d, tpr_d, _ = roc_curve(y_test, y_pred_deep)

    plt.plot(fpr_s, tpr_s, label="Simple")
    plt.plot(fpr_d, tpr_d, label="Deep")
    plt.plot([0, 1], [0, 1], '--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()


def plot_cm(cm, title):
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title(title)
    plt.show()


def plot_loss(history_s, history_d):
    plt.plot(history_s.history['loss'], label='Simple Train')
    plt.plot(history_s.history['val_loss'], label='Simple Val')

    plt.plot(history_d.history['loss'], label='Deep Train')
    plt.plot(history_d.history['val_loss'], label='Deep Val')

    plt.legend()
    plt.title("Loss Curves")
    plt.show()


# =========================
# ERROR ANALYSIS
# =========================
def error_analysis(y_test, y_pred_bin, X_test):
    misclassified = np.where(y_pred_bin.flatten() != y_test.values)[0]

    print("\nTotal errors:", len(misclassified))
    print("Sample errors:")
    print(X_test[misclassified[:5]])


# =========================
# HYPERPARAMETER TEST
# =========================
def hyperparameter_experiment(X_train, y_train, X_test, y_test):
    print("\n--- Hyperparameter Experiments ---")

    learning_rates = [0.01, 0.001]
    batch_sizes = [16, 32]
    epochs_list = [30, 50]

    for lr in learning_rates:
        for bs in batch_sizes:
            for ep in epochs_list:
                model = build_simple(X_train.shape[1], lr=lr)
                train_model(model, X_train, y_train, epochs=ep, batch_size=bs)

                _, _, auc, _ = evaluate(model, X_test, y_test)

                print(f"LR={lr}, BS={bs}, Epochs={ep} → AUC={auc:.3f}")


# =========================
# MAIN
# =========================
def main():
    df = pd.read_csv('Titanic-Dataset.csv')

    # ✅ PREPROCESS FIRST
    df = preprocess(df)

    # 🔍 DEBUG CHECK
    print("\nDATA TYPES AFTER PREPROCESS:")
    print(df.dtypes)

    # ✅ SPLIT + SCALE
    X_train, X_test, y_train, y_test = split_scale(df)

    # Build models
    simple = build_simple(X_train.shape[1])
    deep = build_deep(X_train.shape[1])

    # Train
    history_s = train_model(simple, X_train, y_train)
    history_d = train_model(deep, X_train, y_train)

    # Evaluate
    y_pred_s, y_bin_s, auc_s, cm_s = evaluate(simple, X_test, y_test)
    y_pred_d, y_bin_d, auc_d, cm_d = evaluate(deep, X_test, y_test)

    print(f"\nSimple Model AUC: {auc_s:.3f}")
    print(f"Deep Model AUC: {auc_d:.3f}")

    # Plots
    plot_roc(y_test, y_pred_s, y_pred_d)
    plot_cm(cm_s, "Simple Model Confusion Matrix")
    plot_cm(cm_d, "Deep Model Confusion Matrix")
    plot_loss(history_s, history_d)

    # Error analysis
    error_analysis(y_test, y_bin_d, X_test)

    # Hyperparameter tuning
    hyperparameter_experiment(X_train, y_train, X_test, y_test)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    main()