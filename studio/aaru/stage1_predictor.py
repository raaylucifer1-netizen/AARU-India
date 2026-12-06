import os
import json
import numpy as np
import pandas as pd
import torch
from typing import Dict, Any, List

from .two_tower_net import AaruTwoTowerNet, ProductTextSemanticEncoder
from .consumer_economics import ConsumerEconomicsEngine
from .semantic_analyzer import ProductSemanticAnalyzer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

class Stage1Predictor:
    """
    AARU Stage 1 Quantitative Market Predictor powered by AaruTwoTowerNet.
    Evaluates ANY product concept across millions of Indian personas via learned
    Two-Tower neural embeddings and Indian consumer economic dynamics.

    Provides:
    - Dual-Mode Intent: Direct Cash Purchase Intent vs Financed / EMI Purchase Intent.
    - CIBIL Credit Eligibility Gating & Best EMI Financing Plans.
    - Competitive Benchmarking against existing market substitutes.
    - Household DMU Gatekeeper Authorization Friction.
    - Star Rating, Price Perception & Net Promoter Score.
    """
    def __init__(self, models_dir: str = MODELS_DIR):
        self.models_dir = models_dir
        self.device = torch.device("cpu")
        
        meta_path = os.path.join(models_dir, "two_tower_meta.json")
        weights_path = os.path.join(models_dir, "two_tower_market_net.pt")
        
        if os.path.exists(meta_path) and os.path.exists(weights_path):
            with open(meta_path, "r") as f:
                self.meta = json.load(f)
                
            self.cities = self.meta.get("cities", [])
            self.states = self.meta.get("states", [])
            self.occupations = self.meta.get("occupations", [])
            self.tech_adoptions = self.meta.get("tech_adoptions", [])
            self.educations = self.meta.get("educations", [])
            self.categories = self.meta.get("categories", [])
            self.perception_classes = self.meta.get("perception_classes", ["Great Value", "Fair", "Too Expensive"])
            
            self.city2idx = {c: i for i, c in enumerate(self.cities)}
            self.state2idx = {s: i for i, s in enumerate(self.states)}
            self.occ2idx = {o: i for i, o in enumerate(self.occupations)}
            self.tech2idx = {t: i for i, t in enumerate(self.tech_adoptions)}
            self.edu2idx = {e: i for i, e in enumerate(self.educations)}
            self.cat2idx = {c: i for i, c in enumerate(self.categories)}
            
            state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
            
            num_cities = state_dict["user_tower.city_embed.weight"].shape[0]
            num_states = state_dict["user_tower.state_embed.weight"].shape[0]
            num_occupations = state_dict["user_tower.occ_embed.weight"].shape[0]
            num_tech = state_dict["user_tower.tech_embed.weight"].shape[0]
            num_edu = state_dict["user_tower.edu_embed.weight"].shape[0]
            num_cat = state_dict["product_tower.cat_embed.weight"].shape[0]
            
            latent_dim = self.meta.get("latent_dim", 128)
            num_prod_numeric = self.meta.get("num_prod_numeric", 8)
            
            self.model = AaruTwoTowerNet(
                num_cities=num_cities,
                num_states=num_states,
                num_occupations=num_occupations,
                num_tech_adoptions=num_tech,
                num_educations=num_edu,
                num_categories=num_cat,
                num_user_numeric=20,
                num_prod_numeric=num_prod_numeric,
                latent_dim=latent_dim
            ).to(self.device)
            
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.is_two_tower = True
            self.num_prod_numeric = num_prod_numeric
        else:
            self.is_two_tower = False
            self.model = None

    def predict_persona(self, persona: Dict[str, Any], product: Dict[str, Any]) -> Dict[str, Any]:
        results = self.predict_batch([persona], product)
        return results[0]

    def predict_batch(self, personas_list: List[Dict[str, Any]], product: Dict[str, Any]) -> List[Dict[str, Any]]:
        price = max(float(product.get("price_inr", 2999)), 1.0)
        category = product.get("category", "General")
        name = product.get("name", "Product Concept")
        desc = product.get("description", "")
        specs = product.get("specs", {})
        
        sem = ProductSemanticAnalyzer.analyze(name, price, category, desc, specs)
        benchmark_info = ConsumerEconomicsEngine.get_benchmark(
            category,
            price,
            product_name=name,
            live_market_median=product.get("live_market_median"),
            live_competitors=product.get("live_competitors")
        )
        bench_delta = np.clip(benchmark_info["price_delta_pct"] / 100.0, -1.0, 3.0)
        
        df = pd.DataFrame(personas_list)
        n = len(df)
        
        # 1. User Categoricals & Continuous Tensors
        u_cat = np.zeros((n, 5), dtype=np.int64)
        u_cat[:, 0] = [self.city2idx.get(str(x), 0) for x in df.get("city", [""] * n)]
        u_cat[:, 1] = [self.state2idx.get(str(x), 0) for x in df.get("state", [""] * n)]
        u_cat[:, 2] = [self.occ2idx.get(str(x), 0) for x in df.get("occupation", [""] * n)]
        u_cat[:, 3] = [self.tech2idx.get(str(x), 0) for x in df.get("technology_adoption", [""] * n)]
        u_cat[:, 4] = [self.edu2idx.get(str(x), 0) for x in df.get("education", [""] * n)]
        
        incomes = np.clip(pd.to_numeric(df.get("income_inr", 500000), errors="coerce").fillna(500000).values, 12000.0, None)
        log_income = np.log1p(incomes)
        
        psych_cols = [
            "age", "health_consciousness", "price_sensitivity", "risk_taking",
            "impulse_buying", "discount_preference", "premium_preference",
            "openness", "conscientiousness", "extraversion", "agreeableness",
            "neuroticism", "confidence", "optimism", "patience", "curiosity", "practicality"
        ]
        psych_matrix = np.zeros((n, len(psych_cols)), dtype=np.float32)
        for j, col in enumerate(psych_cols):
            s = df[col] if col in df else pd.Series([50] * n)
            val = pd.to_numeric(s, errors="coerce").fillna(50).values
            psych_matrix[:, j] = val / 100.0
            
        occs = df.get("occupation", ["Professional"] * n).astype(str).values
        ages = pd.to_numeric(df.get("age", 30), errors="coerce").fillna(30).values.astype(int)
        
        credit_scores = np.zeros(n, dtype=np.float32)
        gatekeeper_scores = np.zeros(n, dtype=np.float32)
        cash_strains = np.zeros(n, dtype=np.float32)
        emi_strains = np.zeros(n, dtype=np.float32)
        financing_details_list = []
        
        for i in range(n):
            risk_val = float(psych_matrix[i, 3] * 100.0)
            fin = ConsumerEconomicsEngine.calculate_financing_options(price, incomes[i], occs[i], category=category, risk_taking=risk_val)
            credit_scores[i] = fin["credit_eligibility_score"]
            cash_strains[i] = fin["cash_strain"]
            emi_strains[i] = fin["effective_emi_strain"]
            gatekeeper_scores[i] = ConsumerEconomicsEngine.get_gatekeeper_friction(ages[i], occs[i], incomes[i], price)
            financing_details_list.append(fin)
            
        u_num = np.column_stack([
            (log_income - 13.0) / 1.5,
            credit_scores.reshape(-1, 1),
            gatekeeper_scores.reshape(-1, 1),
            psych_matrix
        ]).astype(np.float32)
        
        # 2. Product Tower Inputs
        matched_cat_idx = self.cat2idx.get(category, 0)
        p_cat = torch.tensor(np.full(n, matched_cat_idx, dtype=np.int64), device=self.device)
        
        # Product Text BoW
        full_text = f"{name} {category} {desc} " + " ".join(f"{k}:{v}" for k, v in specs.items())
        p_bow_single = self.model.text_encoder.text_to_bow(full_text)
        p_bow = p_bow_single.repeat(n, 1).to(self.device)
        
        log_price = np.log1p(price)
        has_emi = 1.0 if ConsumerEconomicsEngine.is_emi_applicable_category(category, price, product_name=name) else 0.0
        high_ticket = 1.0 if price >= 40000.0 else 0.0
        is_consumable = float(ConsumerEconomicsEngine.get_consumable_index(category, name))
        is_luxury = 1.0 if price >= 2500.0 else 0.0
        durability = 1.0 - is_consumable
        entry_barrier = float(np.clip(np.mean(cash_strains) / 5.0, 0.0, 1.0))
        
        target_prod_dim = getattr(self, "num_prod_numeric", 8)
        if target_prod_dim == 8:
            p_num_row = np.array([(log_price - 8.0) / 3.0, has_emi, high_ticket, bench_delta, is_consumable, is_luxury, durability, entry_barrier], dtype=np.float32)
        else:
            p_num_row = np.array([(log_price - 8.0) / 3.0, has_emi, high_ticket, bench_delta, 0.0, 0.0], dtype=np.float32)
            
        p_num = torch.tensor(np.tile(p_num_row, (n, 1)), dtype=torch.float32, device=self.device)
        
        strains = torch.tensor(np.column_stack([
            np.log1p(np.clip(cash_strains, 0.0, 100.0)),
            np.log1p(np.clip(emi_strains, 0.0, 50.0)),
            credit_scores,
            np.full(n, bench_delta, dtype=np.float32)
        ]), dtype=torch.float32, device=self.device)
        
        # 3. Two-Tower Forward Pass
        u_cat_t = torch.tensor(u_cat, dtype=torch.long, device=self.device)
        u_num_t = torch.tensor(u_num, dtype=torch.float32, device=self.device)
        
        with torch.no_grad():
            preds = self.model(u_cat_t, u_num_t, p_cat, p_bow, p_num, strains)
            
        cash_intents = preds["cash_purchase_intent"].cpu().numpy()
        emi_intents = preds["financed_purchase_intent"].cpu().numpy()
        ratings = preds["predicted_rating"].cpu().numpy()
        perc_idx = preds["perception_logits"].argmax(dim=-1).cpu().numpy()
        nps_scores = preds["nps"].cpu().numpy()
        affinities = preds["affinity_score"].cpu().numpy()
        retentions = preds["retention_affinity"].cpu().numpy() if "retention_affinity" in preds else cash_intents
        
        results = []
        for idx in range(n):
            p_label = self.perception_classes[perc_idx[idx]]
            c_int = float(cash_intents[idx])
            e_int = float(emi_intents[idx])
            r_val = float(ratings[idx])
            nps_val = float(nps_scores[idx])
            ret_val = float(retentions[idx])
            fin_info = financing_details_list[idx]
            
            # Real Indian Market Financing Reality:
            # If item is consumable (perfume, food, fashion) or under 10k, financing is NOT applicable.
            if fin_info["is_emi_applicable"] and fin_info["has_emi_advantage"]:
                blended_intent = 0.35 * c_int + 0.65 * e_int
            else:
                blended_intent = c_int
                e_int = c_int  # Zero fake financing lift on perfumes / snacks
                
            if blended_intent >= 60.0 and p_label != "Too Expensive":
                seg = "Promoter"
            elif blended_intent <= 30.0 or p_label == "Too Expensive":
                seg = "Detractor"
            else:
                seg = "Passive"
                
            results.append({
                "predicted_rating": round(r_val, 2),
                "purchase_intent": round(blended_intent, 2),
                "cash_purchase_intent": round(c_int, 2),
                "financed_purchase_intent": round(e_int, 2),
                "retention_affinity": round(ret_val, 2),
                "nps_prediction": round(nps_val, 2),
                "nps_segment": seg,
                "price_perception": p_label,
                "strain_ratio": round(float(cash_strains[idx]), 3),
                "effective_emi_strain": round(float(emi_strains[idx]), 3),
                "credit_eligibility_score": round(float(credit_scores[idx]), 2),
                "gatekeeper_friction": round(float(gatekeeper_scores[idx]), 2),
                "neural_affinity_score": round(float(affinities[idx]), 3),
                "best_financing_plan": fin_info["best_emi_plan"],
                "competitive_benchmark": benchmark_info,
                "economic_tier": sem["economic_tier"],
                "model_type": "AaruDenseMultiversalTwoTowerNet"
            })
            
        return results