"""
Pydantic-схемы запроса/ответа для /predict.

Набор и имена полей ЗЕРКАЛЬНО повторяют колонки X из ноутбука обучения
(model_attrition.ipynb, Этап 2) — модель обучена на sklearn.Pipeline,
который сам делает StandardScaler + OneHotEncoder внутри, поэтому сюда
подаются "сырые" значения, как в исходной таблице, без ручного кодирования.

Границы numeric-полей (ge/le) взяты из min/max реального датасета
(WA_Fn-UseC_-HR-Employee-Attrition.csv) — это защита от совсем безумного
ввода на уровне API, а не бизнес-логика сама по себе.
"""
from typing import Literal
from pydantic import BaseModel, Field


class EmployeeFeatures(BaseModel):
    # --- числовые признаки (23) ---
    Age: int = Field(..., ge=18, le=70, description="Возраст сотрудника")
    DailyRate: int = Field(..., ge=100, le=1500)
    DistanceFromHome: int = Field(..., ge=0, le=50, description="Расстояние до офиса, км")
    Education: int = Field(..., ge=1, le=5, description="1=Below College ... 5=Doctor")
    EnvironmentSatisfaction: int = Field(..., ge=1, le=4)
    HourlyRate: int = Field(..., ge=20, le=110)
    JobInvolvement: int = Field(..., ge=1, le=4)
    JobLevel: int = Field(..., ge=1, le=5)
    JobSatisfaction: int = Field(..., ge=1, le=4)
    MonthlyIncome: int = Field(..., ge=1000, le=25000)
    MonthlyRate: int = Field(..., ge=2000, le=27000)
    NumCompaniesWorked: int = Field(..., ge=0, le=10)
    PercentSalaryHike: int = Field(..., ge=10, le=30)
    PerformanceRating: int = Field(..., ge=1, le=4)
    RelationshipSatisfaction: int = Field(..., ge=1, le=4)
    StockOptionLevel: int = Field(..., ge=0, le=3)
    TotalWorkingYears: int = Field(..., ge=0, le=45)
    TrainingTimesLastYear: int = Field(..., ge=0, le=10)
    WorkLifeBalance: int = Field(..., ge=1, le=4)
    YearsAtCompany: int = Field(..., ge=0, le=45)
    YearsInCurrentRole: int = Field(..., ge=0, le=20)
    YearsSinceLastPromotion: int = Field(..., ge=0, le=20)
    YearsWithCurrManager: int = Field(..., ge=0, le=20)

    # --- категориальные признаки (7) — фиксированный набор значений из обучающих данных ---
    BusinessTravel: Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    Department: Literal["Sales", "Research & Development", "Human Resources"]
    EducationField: Literal[
        "Life Sciences", "Medical", "Marketing",
        "Technical Degree", "Human Resources", "Other",
    ]
    Gender: Literal["Male", "Female"]
    JobRole: Literal[
        "Sales Executive", "Research Scientist", "Laboratory Technician",
        "Manufacturing Director", "Healthcare Representative", "Manager",
        "Sales Representative", "Research Director", "Human Resources",
    ]
    MaritalStatus: Literal["Single", "Married", "Divorced"]
    OverTime: Literal["Yes", "No"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "Age": 34, "DailyRate": 800, "DistanceFromHome": 12, "Education": 3,
                "EnvironmentSatisfaction": 2, "HourlyRate": 65, "JobInvolvement": 3,
                "JobLevel": 2, "JobSatisfaction": 2, "MonthlyIncome": 5500,
                "MonthlyRate": 15000, "NumCompaniesWorked": 2, "PercentSalaryHike": 14,
                "PerformanceRating": 3, "RelationshipSatisfaction": 3,
                "StockOptionLevel": 0, "TotalWorkingYears": 8, "TrainingTimesLastYear": 2,
                "WorkLifeBalance": 2, "YearsAtCompany": 3, "YearsInCurrentRole": 2,
                "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 2,
                "BusinessTravel": "Travel_Rarely", "Department": "Research & Development",
                "EducationField": "Life Sciences", "Gender": "Male",
                "JobRole": "Laboratory Technician", "MaritalStatus": "Single",
                "OverTime": "Yes",
            }
        }
    }


class PredictionResponse(BaseModel):
    probability: float = Field(..., description="Вероятность увольнения, 0..1")
    risk_level: Literal["low", "medium", "high"]


class ErrorResponse(BaseModel):
    error: str
    message: str
    field: str | None = None
