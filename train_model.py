"""
Воспроизводит обучение модели из model_attrition.ipynb (Этап 2),
чтобы получить реальный файл attrition_model.joblib для бэкенда.
Если у тебя уже есть свой сохранённый .joblib — просто замени файл
app/model/attrition_model.joblib на свой, этот скрипт запускать не нужно.
"""
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

RANDOM_STATE = 42

url = "https://raw.githubusercontent.com/nelson-wu/employee-attrition-ml/master/WA_Fn-UseC_-HR-Employee-Attrition.csv"
df = pd.read_csv(url)
df = df.drop(columns=["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"])

y = (df["Attrition"] == "Yes").astype(int)
X = df.drop(columns=["Attrition"])

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

logreg = Pipeline(steps=[
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced",
                                  random_state=RANDOM_STATE)),
])

logreg.fit(X_train, y_train)

joblib.dump(logreg, "app/model/attrition_model.joblib")
print("Модель обучена и сохранена в app/model/attrition_model.joblib")
print("num_cols:", num_cols)
print("cat_cols:", cat_cols)

# распечатаем реальные категории — понадобятся для схемы валидации на бэкенде
for c in cat_cols:
    print(c, "->", sorted(X[c].dropna().unique().tolist()))
