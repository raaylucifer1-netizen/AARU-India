import os
import duckdb
import pandas as pd
from typing import Optional, Dict, Any, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET_GLOB = os.path.join(BASE_DIR, "data", "parquet", "personas_part_*.parquet").replace("\\", "/")

class PersonaRetriever:
    """
    High-performance DuckDB persona retrieval engine.
    Queries the 14.7M+ Indian consumer persona database in sub-second latency.
    """
    def __init__(self, parquet_path: str = PARQUET_GLOB):
        self.parquet_path = parquet_path
        self.con = duckdb.connect()

    def get_by_id(self, persona_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a single persona record by its unique persona_id."""
        query = f"""
            SELECT 
                persona_id, age, gender, city, state, occupation, education, income_inr, language,
                marital_status, children, lifestyle, shopping_frequency, technology_adoption,
                online_shopping_pct, offline_shopping_pct, payment_method, vehicle, health_consciousness,
                food_preference, political_interest, social_media_usage, brand_loyalty, price_sensitivity,
                risk_taking, impulse_buying, discount_preference, premium_preference, preferred_brand,
                communication_style, response_length, openness, conscientiousness, extraversion,
                agreeableness, neuroticism, confidence, optimism, patience, curiosity, practicality,
                emotional_score, trust_in_online_reviews, influencer_susceptibility
            FROM read_parquet('{self.parquet_path}')
            WHERE persona_id = '{persona_id}'
            LIMIT 1
        """
        df = self.con.execute(query).df()
        if len(df) == 0:
            return None
        return df.iloc[0].to_dict()

    def search(
        self,
        city: Optional[str] = None,
        state: Optional[str] = None,
        occupation: Optional[str] = None,
        min_age: Optional[int] = None,
        max_age: Optional[int] = None,
        min_income: Optional[int] = None,
        max_income: Optional[int] = None,
        gender: Optional[str] = None,
        lifestyle: Optional[str] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Filters personas by demographic and socioeconomic criteria."""
        conditions = []
        if city:
            conditions.append(f"city = '{city}'")
        if state:
            conditions.append(f"state = '{state}'")
        if occupation:
            conditions.append(f"occupation = '{occupation}'")
        if min_age is not None:
            conditions.append(f"age >= {min_age}")
        if max_age is not None:
            conditions.append(f"age <= {max_age}")
        if min_income is not None:
            conditions.append(f"income_inr >= {min_income}")
        if max_income is not None:
            conditions.append(f"income_inr <= {max_income}")
        if gender:
            conditions.append(f"gender = '{gender}'")
        if lifestyle:
            conditions.append(f"lifestyle = '{lifestyle}'")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT 
                persona_id, age, gender, city, state, occupation, education, income_inr, language,
                marital_status, children, lifestyle, shopping_frequency, technology_adoption,
                online_shopping_pct, offline_shopping_pct, payment_method, vehicle, health_consciousness,
                food_preference, political_interest, social_media_usage, brand_loyalty, price_sensitivity,
                risk_taking, impulse_buying, discount_preference, premium_preference, preferred_brand,
                communication_style, response_length, openness, conscientiousness, extraversion,
                agreeableness, neuroticism, confidence, optimism, patience, curiosity, practicality,
                emotional_score, trust_in_online_reviews, influencer_susceptibility
            FROM read_parquet('{self.parquet_path}')
            {where_clause}
            LIMIT {limit}
        """
        df = self.con.execute(query).df()
        return df.to_dict('records')

    def get_exemplars(self) -> Dict[str, Dict[str, Any]]:
        """Fetches the 4 reference exemplar personas defined in AARU-BENCH-001 Section 17."""
        exemplar_a = self.search(city="Indore", occupation="Student", max_income=200000, limit=1)
        exemplar_b = self.search(city="Bengaluru", occupation="Software Engineer", min_income=1200000, limit=1)
        exemplar_c = self.search(city="Pune", min_age=28, max_age=36, lifestyle="Balanced", limit=1)
        exemplar_d = self.search(city="Jaipur", occupation="Business Owner", min_age=40, max_age=50, limit=1)

        return {
            "Persona A — Budget-Conscious Student": exemplar_a[0] if exemplar_a else {},
            "Persona B — Technology-Oriented Professional": exemplar_b[0] if exemplar_b else {},
            "Persona C — Fitness-Focused Consumer": exemplar_c[0] if exemplar_c else {},
            "Persona D — Reliability-Conscious Professional": exemplar_d[0] if exemplar_d else {}
        }
