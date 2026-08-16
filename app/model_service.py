"""
Загрузка модели и превращение вероятности в risk_level.
Модель грузится один раз при старте процесса (см. main.py), а не на каждый запрос.
"""
from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "model" / "attrition_model.joblib"

# Порядок не важен для ColumnTransformer (он выбирает колонки по имени),
# но список пригодится, чтобы гарантированно собрать DataFrame с нужными столбцами.
FEATURE_ORDER = [
    "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
    "BusinessTravel", "Department", "EducationField", "Gender", "JobRole",
    "MaritalStatus", "OverTime",
]


class ModelService:
    def __init__(self, model_path: Path = MODEL_PATH):
        self._pipeline = joblib.load(model_path)

    def predict_proba(self, features: dict) -> float:
        row = pd.DataFrame([{k: features[k] for k in FEATURE_ORDER}])
        proba = self._pipeline.predict_proba(row)[0, 1]  # вероятность класса "ушёл" (1)
        return float(proba)

    @staticmethod
    def risk_level(probability: float) -> str:
        if probability < 0.3:
            return "low"
        if probability < 0.6:
            return "medium"
        return "high"


# один инстанс на процесс — переиспользуется между запросами
model_service = ModelService()
