import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

from .stage1_predictor import Stage1Predictor
from .consumer_economics import ConsumerEconomicsEngine
from .market_dynamics import MarketDynamicsEngine
from .semantic_analyzer import ProductSemanticAnalyzer
from .persona_retriever import PersonaRetriever
from .qualitative_agent import QualitativePersonaAgent
from .focus_group import FocusGroupSimulator
from .evaluator import DualStageEvaluator
from .continuous_learner import OnlineContinuousLearner
from .web_intelligence import WebMarketIntelligence

SUGGESTED_CATEGORIES = [
    "Consumer Electronics", "Smart Wearables", "Electric Vehicles", "FMCG & Food",
    "Apparel & Fashion", "Personal Care & Skincare", "Health & Wellness",
    "Home & Kitchen Appliances", "EdTech & Courses", "Fintech & UPI",
    "On-Demand Services", "Automotive", "Luxury Real Estate", "Software & SaaS"
]

SUPPORTED_CATEGORIES = SUGGESTED_CATEGORIES

class UniversalMarketSimulator:
    """
    Enterprise Universal AI Market Simulator for AARU India.
    Implements all 5 Pillars of Market Intelligence:
    - Pillar 1: Dual-Mode Financing (Cash vs EMI Intent), Benchmarks, Gatekeepers.
    - Pillar 2: Two-Tower Neural Network Embeddings (AaruTwoTowerNet).
    - Pillar 3: Temporal Bass Diffusion 24-Month Adoption S-Curve.
    - Pillar 4: Omnichannel GTM Distribution & Payment Mix Recommendation.
    - Pillar 5: Revenue Maximization Frontier (P * Q Price Optimization).
    """
    def __init__(self, sample_size: int = 50000):
        self.sample_size = sample_size
        self.retriever = PersonaRetriever()
        self.predictor = Stage1Predictor()
        self.web_intelligence = WebMarketIntelligence()

    def run_simulation(
        self,
        product_name: str,
        category: str,
        price_inr: float,
        novelty: str = "Incremental Upgrade",
        description: str = "",
        key_specs: Optional[Dict[str, Any]] = None,
        custom_price_points: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Executes a comprehensive 5-Pillar simulation for ANY product concept.
        """
        t0 = time.time()
        price = max(float(price_inr), 1.0)
        print(f"\n[*] Starting AARU 5-Pillar Universal Market Simulation for: '{product_name}'")
        print(f"    Category: {category} | Price: INR {price:,.0f} | Novelty: {novelty}")
        sys.stdout.flush()

        product_dict = {
            "name": product_name,
            "category": category,
            "price_inr": price,
            "novelty": novelty,
            "description": description,
            "specs": key_specs or {}
        }

        # 1. Load representative persona sample
        print(f"[*] [1/6] Extracting {self.sample_size:,} representative personas from 14.7M database...")
        personas = self.retriever.search(limit=self.sample_size)
        print(f"    Loaded {len(personas):,} personas in {time.time() - t0:.2f}s")
        sys.stdout.flush()

        # 2. Stage 1 Two-Tower Neural Quantitative Predictions
        print("[*] [2/6] Running Two-Tower Neural Market Inference (Cash vs Financed)...")
        t_inf0 = time.time()
        preds = self.predictor.predict_batch(personas, product_dict)
        print(f"    Generated {len(preds):,} predictions in {time.time() - t_inf0:.2f}s")
        sys.stdout.flush()

        # Aggregate Macro Metrics
        ratings = [p["predicted_rating"] for p in preds]
        blended_intents = [p["purchase_intent"] for p in preds]
        cash_intents = [p["cash_purchase_intent"] for p in preds]
        emi_intents = [p["financed_purchase_intent"] for p in preds]
        nps_scores = [p["nps_prediction"] for p in preds]
        perceptions = [p["price_perception"] for p in preds]
        affinities = [p["neural_affinity_score"] for p in preds]

        mean_rating = float(np.mean(ratings))
        mean_intent = float(np.mean(blended_intents))
        mean_cash_intent = float(np.mean(cash_intents))
        mean_emi_intent = float(np.mean(emi_intents))
        mean_nps = float(np.mean(nps_scores))
        mean_affinity = float(np.mean(affinities))
        
        promoters = sum(1 for n in preds if n["nps_segment"] == "Promoter") / len(preds) * 100
        passives = sum(1 for n in preds if n["nps_segment"] == "Passive") / len(preds) * 100
        detractors = sum(1 for n in preds if n["nps_segment"] == "Detractor") / len(preds) * 100
        net_nps = promoters - detractors

        fair_pct = sum(1 for p in perceptions if p == "Fair") / len(perceptions) * 100
        great_val_pct = sum(1 for p in perceptions if p == "Great Value") / len(perceptions) * 100
        too_exp_pct = sum(1 for p in perceptions if p == "Too Expensive") / len(perceptions) * 100

        # Star distribution
        rounded_stars = [int(np.clip(np.round(r), 1, 5)) for r in ratings]
        star_dist = {f"{star}_star": round(sum(1 for s in rounded_stars if s == star) / len(rounded_stars) * 100, 2) for star in range(1, 6)}

        # 3. Pillar 5: Revenue Maximization Frontier (P * Q)
        print("[*] [3/6] Computing Revenue Maximization Frontier (P * Q Optimization)...")
        sens_sample = personas[:10000]
        revenue_frontier = MarketDynamicsEngine.calculate_revenue_frontier(self.predictor, sens_sample, product_dict)

        # 4. Pillar 3: Temporal Bass Diffusion S-Curve
        print("[*] [4/6] Modeling 24-Month Temporal Adoption (Bass S-Curve)...")
        bass_diffusion = MarketDynamicsEngine.simulate_temporal_adoption(mean_intent, novelty, category, nps_score=net_nps)

        # 5. Pillar 4: GTM Channel Allocation & Payment Mix
        print("[*] [5/6] Recommending GTM Distribution & Payment Strategy...")
        gtm_strategy = MarketDynamicsEngine.recommend_gtm_strategy(sens_sample, product_dict)

        # Geographic Ranking
        state_map = {}
        for idx, pers in enumerate(personas):
            st = pers["state"]
            if st not in state_map:
                state_map[st] = {"count": 0, "intent_sum": 0.0, "rating_sum": 0.0}
            state_map[st]["count"] += 1
            state_map[st]["intent_sum"] += blended_intents[idx]
            state_map[st]["rating_sum"] += ratings[idx]

        geo_states = []
        for st, data in sorted(state_map.items(), key=lambda x: x[1]["intent_sum"] / x[1]["count"], reverse=True):
            geo_states.append({
                "state": st,
                "sample_profiles": data["count"],
                "purchase_intent": round(data["intent_sum"] / data["count"], 2),
                "average_rating": round(data["rating_sum"] / data["count"], 2)
            })

        # 6. Qualitative Reviews & Focus Group
        print("[*] [6/6] Generating Qualitative Persona Reviews & Synthetic Focus Group...")
        exemplars = self.retriever.get_exemplars()
        qualitative_reviews = []
        for role, pers in exemplars.items():
            agent = QualitativePersonaAgent(pers, self.predictor)
            rev = agent.evaluate_product(product_dict)
            rev["exemplar_role"] = role
            qualitative_reviews.append(rev)

        fg_sim = FocusGroupSimulator(list(exemplars.values()))
        fg_result = fg_sim.run_discussion(product_dict)

        # 7. Live Internet Competitor Benchmarking & Strategic Brutal Truths
        print("[*] [7/7] Executing Live Internet Competitor Benchmarking & Synthesizing Brutal Reality Check...")
        competitor_intel = self.web_intelligence.extract_market_insights(product_name, category, price_inr=price)
        
        # Macro quantitative predictions dict
        macro_dict = {
            "mean_predicted_rating": round(mean_rating, 2),
            "star_rating_distribution": star_dist,
            "blended_purchase_intent_pct": round(mean_intent, 2),
            "cash_purchase_intent_pct": round(mean_cash_intent, 2),
            "financed_purchase_intent_pct": round(mean_emi_intent, 2),
            "financing_lift_pct": round(max(mean_emi_intent - mean_cash_intent, 0.0), 2),
            "neural_affinity_score": round(mean_affinity, 3),
            "nps": {
                "score": round(net_nps, 1),
                "promoters_pct": round(promoters, 1),
                "passives_pct": round(passives, 1),
                "detractors_pct": round(detractors, 1)
            },
            "price_perception": {
                "fair_pct": round(fair_pct, 1),
                "great_value_pct": round(great_val_pct, 1),
                "too_expensive_pct": round(too_exp_pct, 1)
            }
        }
        
        brutal_reality = self.web_intelligence.generate_brutal_reality_check(
            product=product_dict,
            macro_metrics=macro_dict,
            revenue_frontier=revenue_frontier,
            gtm_strategy=gtm_strategy,
            competitor_intel=competitor_intel
        )

        total_time = round(time.time() - t0, 2)
        print(f"[OK] Full 5-Pillar Universal simulation completed in {total_time}s!")
        sys.stdout.flush()

        # Competitive benchmark info
        benchmark_substitute = preds[0]["competitive_benchmark"] if preds else {}

        simulation_output = {
            "simulation_id": f"SIM-{int(time.time())}",
            "product": product_dict,
            "simulation_runtime_sec": total_time,
            "evaluated_sample_size": len(personas),
            "macro_quantitative_predictions": macro_dict,
            "competitive_benchmarking": benchmark_substitute,
            "revenue_optimization_frontier": revenue_frontier,
            "temporal_bass_diffusion": bass_diffusion,
            "gtm_distribution_strategy": gtm_strategy,
            "geographic_interest_ranking": geo_states[:10],
            "qualitative_exemplar_reviews": qualitative_reviews,
            "synthetic_focus_group": fg_result,
            "live_competitor_intelligence": competitor_intel,
            "brutal_reality_check": brutal_reality,
            "continuous_learning_status": OnlineContinuousLearner().get_learning_status()
        }

        # Trigger Self-Learning Background Absorption Loop
        OnlineContinuousLearner().record_query_experience(product_dict, simulation_output, self.predictor)

        # Save result JSON
        safe_name = "".join(c if c.isalnum() else "_" for c in product_name.lower())
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        results_dir = os.path.join(base_dir, "results")
        out_path = os.path.join(results_dir, f"{safe_name}_simulation.json")
        try:
            os.makedirs(results_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(simulation_output, f, indent=2, ensure_ascii=False)
            print(f"[OK] 5-Pillar Simulation report saved to: {out_path}")
        except OSError as exc:
            print(f"[WARN] Could not write simulation report ({out_path}): {exc}")

        return simulation_output