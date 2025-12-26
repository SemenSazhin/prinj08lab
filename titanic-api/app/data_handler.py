import pandas as pd
from typing import List
from .models import ClassStatsResponse

class TitanicDataHandler:
    def __init__(self, csv_path: str = "titanic_train.csv"):
        self.df = pd.read_csv(csv_path)
        
    def get_survived_women_by_class(self) -> List[ClassStatsResponse]:
        """Подсчитать количество выживших женщин по каждому классу"""
        
        women_df = self.df[self.df['Sex'] == 'female']
        
        results = []
        
        for pclass in sorted(women_df['Pclass'].unique()):
            class_women = women_df[
                (women_df['Pclass'] == pclass) & 
                (women_df['Survived'] == 1)
            ]
            
            if not class_women.empty:
                fare_min = class_women['Fare'].min()
                fare_max = class_women['Fare'].max()
                
                result = ClassStatsResponse(
                    pclass=pclass,
                    survived_women_count=len(class_women),
                    fare_min=round(fare_min, 2),
                    fare_max=round(fare_max, 2),
                    fare_range=f"от {round(fare_min, 2)} до {round(fare_max, 2)}"
                )
                results.append(result)
        
        return results
    
    def get_passenger_by_id(self, passenger_id: int) -> dict:
        """Получить данные пассажира по ID"""
        passenger = self.df[self.df['PassengerId'] == passenger_id]
        if passenger.empty:
            return None
        return passenger.iloc[0].to_dict()
    
    def get_passengers_by_class(self, pclass: int) -> List[dict]:
        """Получить всех пассажиров по классу"""
        passengers = self.df[self.df['Pclass'] == pclass]
        return passengers.to_dict('records')
    
    def get_survival_stats(self) -> dict:
        """Общая статистика выживаемости"""
        total = len(self.df)
        survived = self.df['Survived'].sum()
        survival_rate = round(survived / total * 100, 2)
        
        return {
            "total_passengers": total,
            "survived": int(survived),
            "survival_rate": survival_rate,
            "by_class": self.df.groupby('Pclass')['Survived'].mean().round(4).to_dict(),
            "by_sex": self.df.groupby('Sex')['Survived'].mean().round(4).to_dict()
        }
    
    def search_passengers(self, name_contains: str = None, sex: str = None, 
                         min_age: float = None, max_age: float = None) -> List[dict]:
        """Поиск пассажиров по параметрам"""
        filtered_df = self.df.copy()
        
        if name_contains:
            filtered_df = filtered_df[
                filtered_df['Name'].str.contains(name_contains, case=False, na=False)
            ]
        
        if sex:
            filtered_df = filtered_df[filtered_df['Sex'] == sex.lower()]
        
        if min_age is not None:
            filtered_df = filtered_df[filtered_df['Age'] >= min_age]
        
        if max_age is not None:
            filtered_df = filtered_df[filtered_df['Age'] <= max_age]
        
        return filtered_df.to_dict('records')