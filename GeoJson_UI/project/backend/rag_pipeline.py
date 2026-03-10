from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from openai import OpenAI

from backend.query_planner import QueryPlanner
from backend.spatial_engine import SpatialEngine
from backend.sql_engine import SQLEngine
from backend.vector_engine import VectorEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "gnem.duckdb"
DEFAULT_GEOJSON_PATH = PROJECT_ROOT / "data" / "Counties_Georgia.geojson"
DEFAULT_FAISS_PATH = PROJECT_ROOT / "data" / "gnem_faiss.index"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "data" / "vector_metadata.json"


class HybridGeospatialRAGPipeline:
    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        geojson_path: Path = DEFAULT_GEOJSON_PATH,
        faiss_path: Path = DEFAULT_FAISS_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        self.sql_engine = SQLEngine(db_path=db_path)
        self.spatial_engine = SpatialEngine(db_path=db_path, geojson_path=geojson_path)
        self.vector_engine = VectorEngine(faiss_path=faiss_path, metadata_path=metadata_path)
        self.query_planner = QueryPlanner()

        self.llm_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        self.llm_client = OpenAI(
            base_url=self.llm_base_url,
            api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
            timeout=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60")),
            max_retries=0,
        )
        self.available_models = self._list_available_models()
        self.llm_model = os.getenv("OLLAMA_MODEL") or self._choose_default_model()
        if not self.llm_model:
            raise RuntimeError(
                "No Ollama model available. Pull one first (for example: ollama pull qwen3:14b) "
                "or set OLLAMA_MODEL explicitly."
            )
        self.fallback_model_preferences = [
            "qwen3:8b",
            "qwen3:4b",
            "qwen3:1.7b",
            "llama3.2:3b",
            "llama3.2:1b",
            "gemma3:4b",
            "tinyllama:latest",
        ]

    def answer_question(self, question: str) -> dict:
        plan = self.query_planner.plan(question)
        hints = plan.get("hints", {})

        sql_df = pd.DataFrame()
        vector_df = pd.DataFrame()
        geo_df = pd.DataFrame()

        if plan.get("sql"):
            sql_df = self._run_sql_retrieval(question, hints)

        if plan.get("vector"):
            top_k = 14 if plan.get("geo") else 8
            vector_df = self.vector_engine.semantic_company_search(question, top_k=top_k, per_company_limit=6)
            vector_df = self._optional_keyword_filter(vector_df, question)
            if hints.get("oem"):
                vector_df = self._filter_by_oem(vector_df, str(hints["oem"]))

        if plan.get("geo"):
            radius_km = float(hints.get("radius_km", 100.0))
            candidates = self._merge_candidates([vector_df, sql_df])
            candidate_input = None if candidates.empty else candidates

            coords = hints.get("coordinates")
            city = hints.get("city")
            if isinstance(coords, dict) and "lat" in coords and "lon" in coords:
                geo_df = self.spatial_engine.companies_within_radius(
                    lat=float(coords["lat"]),
                    lon=float(coords["lon"]),
                    radius_km=radius_km,
                    candidates=candidate_input,
                )
            elif city:
                geo_df = self.spatial_engine.companies_near_city(
                    city_name=str(city),
                    radius_km=radius_km,
                    candidates=candidate_input,
                )

            if geo_df.empty and candidate_input is not None:
                if isinstance(coords, dict) and "lat" in coords and "lon" in coords:
                    geo_df = self.spatial_engine.companies_within_radius(
                        lat=float(coords["lat"]),
                        lon=float(coords["lon"]),
                        radius_km=radius_km,
                        candidates=None,
                    )
                elif city:
                    geo_df = self.spatial_engine.companies_near_city(
                        city_name=str(city),
                        radius_km=radius_km,
                        candidates=None,
                    )

            geo_df = self._optional_keyword_filter(geo_df, question)
            if hints.get("oem"):
                geo_df = self._filter_by_oem(geo_df, str(hints["oem"]))

        final_df = self._choose_final_results(sql_df=sql_df, vector_df=vector_df, geo_df=geo_df)
        retrieved_chunks = self._build_retrieved_chunks(
            question=question,
            vector_df=vector_df,
            sql_df=sql_df,
            geo_df=geo_df,
            final_df=final_df,
        )
        context = self._format_context(question=question, plan=plan, retrieved_chunks=retrieved_chunks)
        answer = self._generate_answer_with_llm(question=question, context=context, retrieved_chunks=retrieved_chunks)

        return {
            "answer": answer,
            "sources": [self._chunk_source_line(chunk) for chunk in retrieved_chunks[:12]],
            "retrieved_chunks": retrieved_chunks,
            "retrieved_companies": self._df_to_records(final_df.head(25)),
            "plan": plan,
            "model_used": self.llm_model,
        }

    def _choose_default_model(self) -> Optional[str]:
        preferred = [
            "gpt-oss:20b",
            "qwen3:14b",
            "qwen3:8b",
            "llama3.3:70b",
            "llama3.3:8b",
            "deepseek-r1:14b",
            "deepseek-r1:8b",
            "mistral-small3.1:24b",
            "tinyllama:latest",
        ]
        model_ids = self.available_models
        if not model_ids:
            return None
        for candidate in preferred:
            if candidate in model_ids:
                return candidate
        return model_ids[0]

    def _list_available_models(self) -> List[str]:
        try:
            models = self.llm_client.models.list()
            return [m.id for m in getattr(models, "data", []) if getattr(m, "id", None)]
        except Exception:
            return []

    def _run_sql_retrieval(self, question: str, hints: dict) -> pd.DataFrame:
        if hints.get("metric"):
            return self.sql_engine.get_top_companies_by_metric(str(hints["metric"]), limit=15)
        if hints.get("industry_group"):
            return self.sql_engine.get_companies_by_industry(str(hints["industry_group"]))
        if hints.get("oem"):
            return self.sql_engine.get_companies_by_oem(str(hints["oem"]))

        lower = question.lower()
        if "top" in lower and "employment" in lower:
            return self.sql_engine.get_top_companies_by_metric("employment", limit=15)
        return pd.DataFrame()

    @staticmethod
    def _filter_by_oem(df: pd.DataFrame, oem: str) -> pd.DataFrame:
        if df.empty or "primary_oems" not in df.columns:
            return df
        mask = df["primary_oems"].fillna("").str.lower().str.contains(oem.lower())
        return df[mask].copy()

    @staticmethod
    def _optional_keyword_filter(df: pd.DataFrame, question: str) -> pd.DataFrame:
        if df.empty:
            return df

        lowered = question.lower()
        keyword_map = {
            "battery": ["battery"],
            "supplier": ["supplier", "supply"],
            "oem": ["oem"],
            "employment": ["employment", "employees"],
        }

        active_terms: List[str] = []
        for trigger, terms in keyword_map.items():
            if trigger in lowered:
                active_terms.extend(terms)

        if not active_terms:
            return df

        text_cols = ["chunk_text", "product_service", "ev_supply_chain_role", "industry_group", "primary_oems"]
        existing_cols = [col for col in text_cols if col in df.columns]
        if not existing_cols:
            return df

        combined = df[existing_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        mask = combined.apply(lambda t: any(term in t for term in active_terms))
        filtered = df[mask].copy()
        return filtered if not filtered.empty else df

    @staticmethod
    def _merge_candidates(frames: List[pd.DataFrame]) -> pd.DataFrame:
        non_empty = [df for df in frames if not df.empty]
        if not non_empty:
            return pd.DataFrame()

        merged = pd.concat(non_empty, ignore_index=True, sort=False)
        if "company" in merged.columns:
            merged = merged.drop_duplicates(subset=["company"], keep="first")
        return merged

    @staticmethod
    def _choose_final_results(sql_df: pd.DataFrame, vector_df: pd.DataFrame, geo_df: pd.DataFrame) -> pd.DataFrame:
        if not geo_df.empty:
            return geo_df
        if not sql_df.empty and not vector_df.empty:
            merged = pd.concat([sql_df, vector_df], ignore_index=True, sort=False)
            if "company" in merged.columns:
                merged = merged.drop_duplicates(subset=["company"], keep="first")
            return merged
        if not sql_df.empty:
            return sql_df
        if not vector_df.empty:
            return vector_df
        return pd.DataFrame()

    @staticmethod
    def _df_to_records(df: pd.DataFrame) -> List[dict]:
        if df.empty:
            return []
        safe = df.where(pd.notnull(df), None).copy()
        return safe.to_dict(orient="records")

    def _build_retrieved_chunks(
        self,
        question: str,
        vector_df: pd.DataFrame,
        sql_df: pd.DataFrame,
        geo_df: pd.DataFrame,
        final_df: pd.DataFrame,
    ) -> List[Dict[str, object]]:
        chunks: List[Dict[str, object]] = []
        final_companies = set(final_df["company"].dropna().astype(str).tolist()) if "company" in final_df.columns else set()

        if not vector_df.empty:
            for _, row in vector_df.head(6).iterrows():
                chunks.append(
                    {
                        "engine": "vector",
                        "company": row.get("company"),
                        "chunk_type": row.get("chunk_type", "vector_chunk"),
                        "score": float(row.get("hybrid_score", row.get("semantic_score", 0.0))),
                        "text": str(row.get("chunk_text", "")).strip(),
                        "meta": {
                            "semantic_score": row.get("semantic_score"),
                            "lexical_score": row.get("lexical_score"),
                            "chunk_ref": row.get("chunk_id"),
                        },
                        "priority": 1 if str(row.get("company")) in final_companies else 2,
                    }
                )

        if not geo_df.empty:
            for rank, (_, row) in enumerate(geo_df.head(4).iterrows(), start=1):
                distance_km = row.get("distance_km")
                dist_txt = f"{float(distance_km):.2f} km" if pd.notna(distance_km) else "unknown"
                text = (
                    f"Geo match for {row.get('company')}: "
                    f"{row.get('city')}, {row.get('county')} at distance {dist_txt}; "
                    f"lat={row.get('latitude')}, lon={row.get('longitude')}."
                )
                chunks.append(
                    {
                        "engine": "geo",
                        "company": row.get("company"),
                        "chunk_type": "geo_match",
                        "score": 1.0 / rank,
                        "text": text,
                        "meta": {"distance_km": distance_km},
                        "priority": 1,
                    }
                )

        if not sql_df.empty:
            for rank, (_, row) in enumerate(sql_df.head(4).iterrows(), start=1):
                metric_value = row.get("metric_value", row.get("employment"))
                text = (
                    f"SQL result for {row.get('company')}: "
                    f"industry={row.get('industry_group')}, role={row.get('ev_supply_chain_role')}, "
                    f"OEMs={row.get('primary_oems')}, metric={metric_value}."
                )
                chunks.append(
                    {
                        "engine": "sql",
                        "company": row.get("company"),
                        "chunk_type": "sql_result",
                        "score": 1.0 / rank,
                        "text": text,
                        "meta": {"metric_value": metric_value},
                        "priority": 1 if str(row.get("company")) in final_companies else 3,
                    }
                )

        chunks = self._dedupe_chunks(chunks)
        chunks = sorted(chunks, key=lambda x: (x["priority"], -float(x.get("score", 0.0))))
        if not chunks:
            chunks = [
                {
                    "engine": "system",
                    "company": None,
                    "chunk_type": "no_results",
                    "score": 0.0,
                    "text": f"No retrieval hits were found for question: {question}",
                    "meta": {},
                    "priority": 9,
                }
            ]

        out: List[Dict[str, object]] = []
        for idx, chunk in enumerate(chunks[:8], start=1):
            out.append(
                {
                    "chunk_id": f"C{idx}",
                    "engine": chunk["engine"],
                    "company": chunk.get("company"),
                    "chunk_type": chunk.get("chunk_type"),
                    "score": round(float(chunk.get("score", 0.0)), 4),
                    "text": str(chunk.get("text", "")),
                    "meta": chunk.get("meta", {}),
                }
            )
        return out

    @staticmethod
    def _dedupe_chunks(chunks: List[Dict[str, object]]) -> List[Dict[str, object]]:
        seen = set()
        out = []
        for chunk in chunks:
            key = (
                chunk.get("engine"),
                chunk.get("company"),
                str(chunk.get("chunk_type")),
                str(chunk.get("text", ""))[:180],
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(chunk)
        return out

    def _format_context(self, question: str, plan: dict, retrieved_chunks: List[Dict[str, object]]) -> str:
        lines = [
            f"Question: {question}",
            f"Plan Classification: {plan.get('classification')}",
            "Retrieved Chunks:",
        ]
        for chunk in retrieved_chunks:
            company = chunk.get("company") or "N/A"
            chunk_text = str(chunk.get("text", "")).strip()
            if len(chunk_text) > 140:
                chunk_text = chunk_text[:140] + "..."
            lines.append(
                f"[{chunk['chunk_id']}] engine={chunk['engine']} | company={company} | "
                f"type={chunk['chunk_type']} | score={chunk['score']}"
            )
            lines.append(chunk_text)
        return "\n".join(lines).strip()

    @staticmethod
    def _chunk_source_line(chunk: Dict[str, object]) -> str:
        snippet = str(chunk.get("text", "")).replace("\n", " ").strip()
        if len(snippet) > 140:
            snippet = snippet[:140] + "..."
        return (
            f"[{chunk.get('chunk_id')}] {chunk.get('engine')} | "
            f"{chunk.get('company') or 'N/A'} | score={chunk.get('score')} | {snippet}"
        )

    def _generate_answer_with_llm(self, question: str, context: str, retrieved_chunks: List[Dict[str, object]]) -> str:
        self.available_models = self._list_available_models()
        system_prompt = (
            "You are a geospatial enterprise analyst. "
            "You MUST answer only from the retrieved chunks and cite chunk IDs like [C3]. "
            "If evidence is missing or ambiguous, say so clearly."
        )
        user_prompt = (
            f"{context}\n\n"
            "Instructions:\n"
            "1. Answer the question directly.\n"
            "2. Include at least 2 chunk citations when evidence exists.\n"
            "3. Do not fabricate company names, distances, OEM links, or metrics.\n"
            "4. End with a short 'Evidence Gaps' line."
        )
        model_candidates = [self.llm_model] + self._oom_fallback_candidates(self.llm_model)
        max_model_attempts = int(os.getenv("OLLAMA_MAX_MODEL_ATTEMPTS", "2"))
        model_candidates = model_candidates[:max(1, max_model_attempts)]
        last_exc: Optional[Exception] = None
        request_timeout = float(os.getenv("OLLAMA_REQUEST_TIMEOUT_SECONDS", "35"))
        for model_name in model_candidates:
            try:
                response = self.llm_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=80,
                    timeout=request_timeout,
                    extra_body={"options": {"num_predict": 80, "num_ctx": 1024}},
                )
                self.llm_model = model_name
                content = response.choices[0].message.content if response.choices else None
                if not content:
                    raise RuntimeError(f"Ollama returned an empty response for model '{model_name}'.")
                return content.strip()
            except Exception as exc:
                last_exc = exc
                if self._is_memory_error(exc) or self._is_model_unavailable_error(exc) or self._is_timeout_error(exc):
                    continue
                raise RuntimeError(
                    f"Ollama LLM call failed for model '{model_name}'. "
                    f"Verify Ollama is running at {self.llm_base_url}. Error: {exc}"
                ) from exc

        # Last-resort fast fallback to avoid indefinite UI blocking.
        return self._fast_fallback_answer(question=question, retrieved_chunks=retrieved_chunks, error=last_exc)

    def _oom_fallback_candidates(self, current_model: str) -> List[str]:
        available = [m for m in self.available_models if m != current_model]
        ordered: List[str] = []

        for pref in self.fallback_model_preferences:
            if pref in available and pref not in ordered:
                ordered.append(pref)

        current_size = self._model_size_b(current_model)
        dynamic = sorted(available, key=self._model_sort_key)
        for candidate in dynamic:
            candidate_size = self._model_size_b(candidate)
            if current_size is None or candidate_size is None or candidate_size < current_size:
                if candidate not in ordered:
                    ordered.append(candidate)
        return ordered

    @staticmethod
    def _model_size_b(model_name: str) -> Optional[float]:
        match = re.search(r"(\d+(?:\.\d+)?)b", model_name.lower())
        if not match:
            return None
        return float(match.group(1))

    @classmethod
    def _model_sort_key(cls, model_name: str) -> tuple:
        size = cls._model_size_b(model_name)
        # Unknown-size tags (for example tinyllama:latest) are placed at the end.
        return (size is None, float(size) if size is not None else 10_000.0, model_name)

    @staticmethod
    def _is_memory_error(exc: Exception) -> bool:
        text = str(exc).lower()
        memory_signals = [
            "requires more system memory",
            "out of memory",
            "insufficient memory",
            "cuda out of memory",
        ]
        return any(signal in text for signal in memory_signals)

    @staticmethod
    def _is_model_unavailable_error(exc: Exception) -> bool:
        text = str(exc).lower()
        signals = [
            "model not found",
            "pull model",
            "does not exist",
        ]
        return any(signal in text for signal in signals)

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        text = str(exc).lower()
        signals = [
            "timed out",
            "readtimeout",
            "apitimeouterror",
        ]
        return any(signal in text for signal in signals)

    @staticmethod
    def _fast_fallback_answer(question: str, retrieved_chunks: List[Dict[str, object]], error: Optional[Exception]) -> str:
        companies: List[str] = []
        citations: List[str] = []
        for chunk in retrieved_chunks:
            company = chunk.get("company")
            cid = chunk.get("chunk_id")
            if company and company not in companies:
                companies.append(str(company))
            if cid:
                citations.append(f"[{cid}]")
            if len(companies) >= 4 and len(citations) >= 2:
                break

        if companies:
            refs = " ".join(citations[:2]) if citations else ""
            items = ", ".join(companies[:4])
            return (
                f"Top matches based on retrieved evidence for '{question}': {items}. "
                f"{refs}\nEvidence Gaps: Ollama response timed out, so this is a fast fallback summary."
            )

        return (
            f"I could not generate a model answer in time for '{question}'. "
            "No high-confidence chunks were available. "
            "Evidence Gaps: backend fell back due Ollama timeout."
        )
