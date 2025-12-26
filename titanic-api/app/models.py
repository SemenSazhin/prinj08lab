from pydantic import BaseModel
from typing import Optional

class Passenger(BaseModel):
    PassengerId: int
    Survived: int
    Pclass: int
    Name: str
    Sex: str
    Age: Optional[float] = None
    SibSp: int
    Parch: int
    Ticket: str
    Fare: float
    Cabin: Optional[str] = None
    Embarked: Optional[str] = None

class ClassStatsResponse(BaseModel):
    pclass: int
    survived_women_count: int
    fare_min: float
    fare_max: float
    fare_range: str