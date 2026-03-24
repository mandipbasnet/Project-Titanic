# Titanic Survival Prediction
### A Beginner Machine Learning Project | Binary Classification

---

## Project Overview

This project predicts whether a passenger survived the 1912 Titanic disaster using machine learning. It is built on the [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic) and covers the full data science pipeline — from raw data to model evaluation.

**Type:** Binary Classification (Survived = 1, Died = 0)  
**Model Used:** Logistic Regression  
**Final Accuracy:** 80.45%  
**ROC-AUC Score:** 0.8772  

---

## Dataset

| File | Rows | Purpose |
|---|---|---|
| `train.csv` | 891 | Training data with labels |
| `test.csv` | 418 | Test data for prediction |

### Features

| Column | Type | Description |
|---|---|---|
| `PassengerId` | int | Unique passenger index |
| `Survived` | int (0/1) | Target variable |
| `Pclass` | int (1/2/3) | Ticket class — proxy for wealth |
| `Name` | string | Passenger name |
| `Sex` | string | Male / Female |
| `Age` | float | Age in years (~20% missing) |
| `SibSp` | int | Number of siblings/spouses aboard |
| `Parch` | int | Number of parents/children aboard |
| `Ticket` | string | Ticket number |
| `Fare` | float | Ticket price |
| `Cabin` | string | Cabin number (~77% missing) |
| `Embarked` | string | Port of embarkation (C, Q, S) |

---

## Project Structure

```
titanic-ml/
│
├── train.csv               # Training dataset
├── test.csv                # Test dataset
├── titanic.ipynb           # Main Jupyter Notebook
└── README.md               # Project documentation
```

---

## Pipeline

### Step 1 — Load & Explore Data
```python
import pandas as pd

df = pd.read_csv('train.csv')

df.head()          # First 5 rows
df.info()          # Column types and missing values
df.describe()      # Basic statistics
df.shape           # (891, 12)
```

---

### Step 2 — Handle Missing Values

| Column | Missing % | Action |
|---|---|---|
| `Age` | ~20% | Fill with **median** |
| `Cabin` | ~77% | **Drop** the column |
| `Embarked` | <1% | Fill with **mode** |

```python
# Fill Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Drop Cabin — too much missing data
df.drop(columns=['Cabin'], inplace=True)

# Fill Embarked with most common port
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Verify — should print all zeros
print(df.isnull().sum())
```

**Why median for Age?**  
Median is more robust to outliers than mean. A few very old or very young passengers would skew the mean — median ignores that.

---

### Step 3 — Exploratory Data Analysis (EDA)

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Overall survival rate
print(df['Survived'].value_counts(normalize=True) * 100)

# Survival by Sex
print(df.groupby('Sex')['Survived'].mean() * 100)

# Survival by Pclass
print(df.groupby('Pclass')['Survived'].mean() * 100)

# Visualize Sex vs Survival
sns.barplot(x='Sex', y='Survived', data=df)
plt.title('Survival Rate by Sex')
plt.show()

# Visualize Pclass vs Survival
sns.barplot(x='Pclass', y='Survived', data=df)
plt.title('Survival Rate by Passenger Class')
plt.show()

# Combined view
sns.barplot(x='Pclass', y='Survived', hue='Sex', data=df)
plt.title('Survival Rate by Class and Sex')
plt.show()
```

**Key Findings:**

| Group | Survival Rate |
|---|---|
| Female | ~74% |
| Male | ~19% |
| 1st Class | ~63% |
| 2nd Class | ~47% |
| 3rd Class | ~24% |

> "Women and children first" was the actual evacuation protocol. First class cabins were closer to lifeboats. This is real history encoded in data.

---

### Step 4 — Feature Engineering

```python
# Encode Sex: male=0, female=1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# One-hot encode Embarked
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# Create FamilySize from SibSp and Parch
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Drop useless columns
df.drop(columns=['PassengerId', 'Name', 'Ticket', 'SibSp', 'Parch'], inplace=True)

print(df.columns.tolist())
```

**Final Columns:**
```
Survived, Pclass, Sex, Age, Fare, FamilySize, Embarked_Q, Embarked_S
```

---

### Step 5 — Build the Model

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Separate features and target
X = df.drop(columns=['Survived'])
y = df['Survived']

# Train/Test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Logistic Regression
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
```

**Why Logistic Regression first?**  
It's transparent, fast, and interpretable. You can inspect the weights it learned and understand *why* it makes each prediction.

**Feature Weights Learned:**
```python
import pandas as pd
weights = pd.Series(model.coef_[0], index=X.columns)
print(weights.sort_values(ascending=False))
```

---

### Step 6 — Evaluate Results

```python
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score
)

# Accuracy
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Died', 'Survived'])
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.show()

# Classification Report
print(classification_report(y_test, y_pred, target_names=['Died', 'Survived']))

# ROC-AUC
auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
print(f"ROC-AUC Score: {auc:.4f}")
```

---

## Results

```
========================================
        MODEL EVALUATION SUMMARY
========================================
Accuracy  : 80.45%
ROC-AUC   : 0.8772
========================================
```

| Metric | Score | Interpretation |
|---|---|---|
| Baseline (predict all die) | 62% | No learning |
| Our Model Accuracy | **80.45%** | +18% over baseline |
| ROC-AUC | **0.8772** | Good model |

---

## Key Insights

1. **Sex is the strongest predictor** — Female survival rate (~74%) vs Male (~19%)
2. **Pclass directly correlates with survival** — Wealth = lifeboat access
3. **Median imputation for Age** is better than mean due to outliers
4. **77% missing Cabin data** makes it useless — dropping is honest
5. **FamilySize** captures social dynamics better than SibSp and Parch separately

---

## What to Improve Next

| Direction | Expected Gain |
|---|---|
| Try Random Forest / XGBoost | ~83–85% accuracy |
| Extract title from Name (Mr., Mrs., Dr.) | Better age/status signal |
| Create Age groups (child, adult, elderly) | Handles age non-linearity |
| Hyperparameter tuning | Fine-tune model parameters |

---

## Requirements

```
pandas
matplotlib
seaborn
scikit-learn
jupyter
```

Install with:
```bash
pip install pandas matplotlib seaborn scikit-learn jupyter
```

---

## Author

**Mandip Basnet**  
BCA Student — Tribhuvan University, Nepal  
Self-studying Data Science & Machine Learning

---

## Reference

- [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
- [scikit-learn Documentation](https://scikit-learn.org/)
- [pandas Documentation](https://pandas.pydata.org/)
