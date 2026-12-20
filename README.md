# Titanic Survival Analysis

Exploratory Data Analysis (EDA), data cleaning, categorical feature encoding, and Logistic Regression classification on the Titanic passenger dataset (`titanic.csv`) to predict passenger survival.

> **Note:** The original `.ipynb` file was lost, so [`titanic_survival_analysis.ipynb`](./titanic_survival_analysis.ipynb) was reconstructed cell-by-cell from the original PDF export ([`Surviving Passengers on Titanic Ship - Analytics.pdf`](./Surviving%20Passengers%20on%20Titanic%20Ship%20-%20Analytics.pdf), May 2021). All charts below are cropped directly from the original PDF output.

## Dataset Overview

- **Raw size:** `891` rows × `12` columns (`float64(2)`, `int64(5)`, `object(5)`, `83.6+ KB`)
- **Columns:** `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`
- **Missing values (before cleaning):**

| Column | Non-null | Missing |
| --- | ---: | ---: |
| `Age` | 714 | **177** |
| `Cabin` | 204 | **687** |
| `Embarked` | 889 | **2** |
| All other columns | 891 | 0 |

- **Cleaned dataset size:** `712` rows (after dropping `Cabin` and removing remaining rows with null values)

---

## Exploratory Data Analysis

### 1. Overall Survival Count
```python
sns.countplot(x='Survived', data=titanic_data)
```
![Overall Survival Count](screenshots/01_survival_count.png)

### 2. Survival by Sex
Female passengers survived at a much higher rate than male passengers.
```python
sns.countplot(x='Survived', hue='Sex', data=titanic_data)
```
![Survival by Sex](screenshots/02_survival_by_sex.png)

### 3. Survival by Passenger Class (`Pclass`)
Third-class passengers accounted for the largest share of non-survivors, while first-class passengers were the only group where survivors outnumbered non-survivors.
```python
sns.countplot(x='Survived', hue='Pclass', data=titanic_data)
```
![Survival by Passenger Class](screenshots/03_survival_by_pclass.png)

### 4. Age Distribution
Most passengers were between roughly 18 and 40 years old.
```python
titanic_data['Age'].plot.hist()
```
![Age Distribution](screenshots/04_age_distribution.png)

### 5. Fare Distribution
Ticket fares are heavily right-skewed, with most passengers paying under 100.
```python
titanic_data['Fare'].plot.hist()
```
![Fare Distribution](screenshots/05_fare_distribution.png)

### 6. Siblings / Spouses Aboard (`SibSp`)
The majority of passengers traveled without siblings or a spouse.
```python
sns.countplot(x='SibSp', data=titanic_data)
```
![SibSp Count](screenshots/06_sibsp_count.png)

### 7. Age Distribution by Passenger Class
First-class passengers tended to be older than second- and third-class passengers.
```python
sns.boxplot(x='Pclass', y='Age', data=titanic_data)
```
![Age by Passenger Class Boxplot](screenshots/08_age_by_pclass_boxplot.png)

---

## Data Cleaning & Missing Values

### Before Cleaning
`Cabin` is missing for 687 of 891 rows, and `Age` is missing for 177 rows (`Embarked` is missing 2 rows).
```python
sns.heatmap(titanic_data.isnull(), cmap='viridis')
```
![Missing Values Before Cleaning](screenshots/07_missing_values_before.png)

### After Dropping `Cabin` and Null Rows
```python
titanic_data.drop('Cabin', axis=1, inplace=True)
titanic_data.dropna(inplace=True)
sns.heatmap(titanic_data.isnull(), cmap='viridis')
```
![Missing Values After Cleaning](screenshots/09_missing_values_after.png)

---

## Feature Engineering

Categorical columns (`Sex`, `Pclass`, `Embarked`) were one-hot encoded with `drop_first=True` to avoid multicollinearity, concatenated to the DataFrame, and the original identifier/text columns (`Sex`, `Embarked`, `PassengerId`, `Name`, `Ticket`) were dropped.

Final columns used for modeling (`712` rows):
`Survived` (target), `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `male`, `Q`, `S`, `2`, `3`

---

## Model & Evaluation

A **Logistic Regression** classifier (`solver='liblinear'`, `C=1.0`, `penalty='l2'`) was trained on a 70/30 train–test split (`test_size=0.3`, `random_state=1`, giving **214** test samples).

### Accuracy
**`78.50%`** (`0.78504672897196259`)

### Confusion Matrix
```text
[[105,  21],
 [ 25,  63]]
```

| | Predicted: 0 (Did Not Survive) | Predicted: 1 (Survived) |
| --- | ---: | ---: |
| **Actual: 0 (Did Not Survive)** | 105 | 21 |
| **Actual: 1 (Survived)** | 25 | 63 |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `0` (Did Not Survive) | 0.81 | 0.83 | 0.82 | 126 |
| `1` (Survived) | 0.75 | 0.72 | 0.73 | 88 |
| **avg / total** | **0.78** | **0.79** | **0.78** | **214** |

---

## Correlation Analysis

```python
titanic_data.corr()
sns.heatmap(titanic_data.corr(), annot=True)
```
![Correlation Heatmap](screenshots/10_correlation_heatmap.png)

Notable correlations with `Survived`:

| Feature | Correlation |
| --- | ---: |
| `male` | `-0.537` |
| `Pclass` | `-0.356` |
| `3` (3rd class) | `-0.335` |
| `Fare` | `+0.266` |
| `S` (Southampton) | `-0.159` |
| `Parch` | `+0.095` |
| `2` (2nd class) | `+0.087` |
| `Age` | `-0.082` |
| `Q` (Queenstown) | `-0.049` |
| `SibSp` | `-0.016` |

---

## Running the Notebook

1. Download the standard Titanic dataset (`titanic.csv`, 891 rows — e.g., from Kaggle) and place it in the repository root.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter and open [`titanic_survival_analysis.ipynb`](./titanic_survival_analysis.ipynb):
   ```bash
   jupyter notebook titanic_survival_analysis.ipynb
   ```

> **Compatibility updates vs. original 2021 PDF:**
> - Replaced `from sklearn.cross_validation import train_test_split` with `from sklearn.model_selection import train_test_split` (removed in scikit-learn 0.20).
> - Updated `import matplotlib as plt` to `import matplotlib.pyplot as plt`.
> - Passed `solver='liblinear'` to `LogisticRegression` to match the original default behavior.
> - Wrapped `classification_report(...)` in `print(...)` for readable formatting.
