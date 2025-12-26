from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd

app = FastAPI()

# Загружаем данные при старте приложения
try:
    df = pd.read_csv("titanic_train.csv")
except FileNotFoundError:
    print("Ошибка: файл titanic_train.csv не найден")
    df = pd.DataFrame()

class ClassStats(BaseModel):
    pclass: int
    survived_women_count: int
    fare_min: float
    fare_max: float
    fare_range: str

@app.get("/")
def root():
    return {"message": "Titanic API", "docs": "/docs"}

@app.get("/survived-women-by-class", response_model=List[ClassStats])
def get_survived_women_by_class():
    """
    Подсчитать количество выживших женщин по каждому классу обслуживания,
    указав диапазон платы за проезд (от … и до …).
    """
    if df.empty:
        raise HTTPException(status_code=500, detail="Данные не загружены")
    
    # Фильтруем только женщин
    women = df[df['Sex'] == 'female']
    
    results = []
    
    for pclass in [1, 2, 3]:
        # Фильтруем выживших женщин по классу
        class_women = women[
            (women['Pclass'] == pclass) & 
            (women['Survived'] == 1)
        ]
        
        if len(class_women) > 0:
            fare_min = float(class_women['Fare'].min())
            fare_max = float(class_women['Fare'].max())
            
            results.append(ClassStats(
                pclass=pclass,
                survived_women_count=int(len(class_women)),
                fare_min=round(fare_min, 2),
                fare_max=round(fare_max, 2),
                fare_range=f"от {round(fare_min, 2)} до {round(fare_max, 2)}"
            ))
    
    return results

@app.get("/passenger/{passenger_id}")
def get_passenger(passenger_id: int):
    """Получить данные пассажира по ID"""
    if df.empty:
        raise HTTPException(status_code=500, detail="Данные не загружены")
    
    passenger = df[df['PassengerId'] == passenger_id]
    
    if passenger.empty:
        raise HTTPException(status_code=404, detail="Пассажир не найден")
    
    return passenger.iloc[0].to_dict()

@app.get("/stats")
def get_stats():
    """Базовая статистика"""
    if df.empty:
        raise HTTPException(status_code=500, detail="Данные не загружены")
    
    return {
        "total_passengers": int(len(df)),
        "survived": int(df['Survived'].sum()),
        "survival_rate": float(round(df['Survived'].mean() * 100, 2))
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)