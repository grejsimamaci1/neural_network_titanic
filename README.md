# 🚢 Titanic Survival Prediction with Neural Networks

This project implements and compares multiple neural network models to predict passenger survival on the RMS Titanic dataset.

## 📌 Objective
- Build and compare:
  - Simple Neural Network
  - Deep Neural Network
- Evaluate using:
  - AUC (ROC)
  - Confusion Matrix
  - Loss curves
- Perform:
  - Error analysis
  - Hyperparameter tuning

---

## 📂 Dataset

- Source: Kaggle Titanic Dataset  
- File: `Titanic-Dataset.csv`

### Target Variable
- `Survived`  
  - 0 → Did not survive  
  - 1 → Survived  

---

## ⚙️ Features Used

After preprocessing:

- `Pclass`
- `Sex`
- `Age`
- `SibSp`
- `Parch`
- `Fare`
- `Embarked_Q`
- `Embarked_S`

---

## 🔧 Preprocessing

Steps applied:

1. Removed unnecessary columns:
   - `PassengerId`, `Name`, `Ticket`, `Cabin`

2. Encoded categorical variables:
   - `Sex` → male=0, female=1
   - `Embarked` → one-hot encoding

3. Handled missing values:
   - `Age` → median
   - `Embarked` → mode

4. Converted all data to numeric

5. Feature scaling:
   - `StandardScaler`

---

## 🧠 Models

### 1. Simple Neural Network
- Dense (16, ReLU)
- Dense (1, Sigmoid)

### 2. Deep Neural Network
- Dense (64, ReLU) + L2
- Dropout (0.3)
- Dense (32, ReLU)
- Dropout (0.3)
- Dense (16, ReLU)
- Dense (1, Sigmoid)

---

## 🏋️ Training

- Loss: `binary_crossentropy`
- Optimizer: `Adam`
- Early stopping enabled
- Validation split: 20%

---

## 📊 Evaluation

Metrics used:
- AUC (Area Under Curve)
- ROC Curve
- Confusion Matrix
- Loss Curves

---

## 📈 Results

| Model | AUC |
|------|-----|
| Simple NN | ~0.85 |
| Deep NN | ~0.85 |

### ✅ Observations
- Both models perform well
- Simple model slightly better
- Deep model shows slight overfitting

---

## 🔍 Error Analysis

- ~30 misclassified samples
- Causes:
  - Limited dataset size
  - Missing feature complexity

---

## ⚙️ Hyperparameter Tuning

Tested:
- Learning Rate: `0.01`, `0.001`
- Batch Size: `16`, `32`
- Epochs: `30`, `50`

### 🏆 Best Configuration

- Learning Rate: `0.001`
- Batch Size: `32`
- Epochs: `30`
- AUC: ~0.859

---

## 📌 Conclusion

- Increasing model depth did not improve performance
- Simpler models generalize better on small datasets
- Hyperparameter tuning had a stronger impact than model complexity

---

## 🚀 How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
python exercise.py