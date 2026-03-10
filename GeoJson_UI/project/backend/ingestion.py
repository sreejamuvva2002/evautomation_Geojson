from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import duckdb
import faiss
import numpy as np
import pandas as pd

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIMENSION = 384

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_EXCEL_PATH = DATA_DIR / "gnem_companies.xlsx"
DEFAULT_GEOJSON_PATH = DATA_DIR / "Counties_Georgia.geojson"
DEFAULT_DB_PATH = DATA_DIR / "gnem.duckdb"
DEFAULT_FAISS_PATH = DATA_DIR / "gnem_faiss.index"
DEFAULT_METADATA_PATH = DATA_DIR / "vector_metadata.json"


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    def _clean(name: str) -> str:
        cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
        return cleaned.strip("_")

    df = df.copy()
    df.columns = [_clean(col) for col in df.columns]
    return df


def normalize_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def extract_city_county(location: object) -> Tuple[Optional[str], Optional[str]]:
    if pd.isna(location):
        return None, None

    text = str(location).strip()
    if not text:
        return None, None

    parts = [p.strip() for p in text.split(",") if p.strip()]
    city = parts[0].title() if parts else None

    county_match = re.search(r"([A-Za-z][A-Za-z\s\-']+?)\s+County", text, flags=re.IGNORECASE)
    county = county_match.group(1).strip().title() if county_match else None

    if not county and len(parts) > 1:
        maybe_county = parts[1].replace("County", "").strip()
        county = maybe_county.title() if maybe_county else None

    return city, county


def _iter_coordinates(geometry: dict) -> Iterable[Tuple[float, float]]:
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates", [])

    if geom_type == "Polygon":
        for ring in coords:
            for lon, lat in ring:
                yield float(lat), float(lon)
    elif geom_type == "MultiPolygon":
        for polygon in coords:
            for ring in polygon:
                for lon, lat in ring:
                    yield float(lat), float(lon)


def _mean_lat_lon(points: List[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    if not points:
        return None
    arr = np.array(points, dtype=np.float32)
    lat = float(arr[:, 0].mean())
    lon = float(arr[:, 1].mean())
    return lat, lon


def load_county_centroids(geojson_path: Path) -> Dict[str, Tuple[float, float]]:
    with geojson_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    centroids: Dict[str, Tuple[float, float]] = {}
    for feature in payload.get("features", []):
        props = feature.get("properties", {})
        geometry = feature.get("geometry", {})
        points = list(_iter_coordinates(geometry))
        centroid = _mean_lat_lon(points)
        if not centroid:
            continue

        county_name = (
            props.get("NAME10")
            or props.get("NAME")
            or props.get("NAMELSAD10", "").replace("County", "").strip()
        )
        if county_name:
            key = str(county_name).strip().lower()
            centroids[key] = centroid

    return centroids


def attach_coordinates(df: pd.DataFrame, county_centroids: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    out = df.copy()
    cities: List[Optional[str]] = []
    counties: List[Optional[str]] = []
    lats: List[Optional[float]] = []
    lons: List[Optional[float]] = []

    for _, row in out.iterrows():
        city, county = extract_city_county(row.get("location"))
        cities.append(city)
        counties.append(county)

        lat = None
        lon = None
        if county:
            county_key = county.strip().lower()
            if county_key in county_centroids:
                lat, lon = county_centroids[county_key]

        lats.append(lat)
        lons.append(lon)

    out["city"] = cities
    out["county"] = counties
    out["latitude"] = lats
    out["longitude"] = lons
    return out


def _safe_float(value: object) -> Optional[float]:
    if pd.isna(value):
        return None
    try:
        return float(value)
    except Exception:
        return None


def _company_slug(company: str, fallback_idx: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", company.lower()).strip("-")
    return slug or f"company-{fallback_idx}"


def build_chunk_records(df: pd.DataFrame) -> List[dict]:
    records: List[dict] = []
    for row_idx, (_, row) in enumerate(df.iterrows()):
        company = normalize_cell(row.get("company")) or f"Unknown Company {row_idx + 1}"
        company_slug = _company_slug(company, row_idx + 1)

        category = normalize_cell(row.get("category"))
        industry_group = normalize_cell(row.get("industry_group"))
        location = normalize_cell(row.get("location"))
        facility_type = normalize_cell(row.get("primary_facility_type"))
        ev_role = normalize_cell(row.get("ev_supply_chain_role"))
        primary_oems = normalize_cell(row.get("primary_oems"))
        affiliation_type = normalize_cell(row.get("supplier_or_affiliation_type"))
        product_service = normalize_cell(row.get("product_service"))
        ev_relevant = normalize_cell(row.get("ev_battery_relevant"))
        classification = normalize_cell(row.get("classification_method"))
        city = normalize_cell(row.get("city"))
        county = normalize_cell(row.get("county"))
        employment = _safe_float(row.get("employment"))
        latitude = _safe_float(row.get("latitude"))
        longitude = _safe_float(row.get("longitude"))

        base = {
            "company": company,
            "category": category,
            "industry_group": industry_group,
            "location": location,
            "city": city,
            "county": county,
            "ev_supply_chain_role": ev_role,
            "primary_oems": primary_oems,
            "supplier_or_affiliation_type": affiliation_type,
            "employment": employment,
            "product_service": product_service,
            "ev_battery_relevant": ev_relevant,
            "classification_method": classification,
            "primary_facility_type": facility_type,
            "latitude": latitude,
            "longitude": longitude,
            "row_index": int(row_idx),
            "source_dataset": "GNEM updated excel.xlsx",
        }

        chunk_templates = {
            "company_profile": (
                "Company Profile\n"
                f"Company: {company}\n"
                f"Category: {category}\n"
                f"Industry Group: {industry_group}\n"
                f"Primary Facility Type: {facility_type}\n"
                f"EV Supply Chain Role: {ev_role}\n"
                f"Classification Method: {classification}"
            ),
            "supply_chain": (
                "Supply Chain Relationships\n"
                f"Company: {company}\n"
                f"Primary OEMs: {primary_oems}\n"
                f"Supplier / Affiliation Type: {affiliation_type}\n"
                f"EV / Battery Relevant: {ev_relevant}\n"
                f"EV Supply Chain Role: {ev_role}"
            ),
            "products_capabilities": (
                "Products and Capabilities\n"
                f"Company: {company}\n"
                f"Product / Service: {product_service}\n"
                f"Industry Group: {industry_group}\n"
                f"Category: {category}"
            ),
            "geo_operations": (
                "Geographic Operations\n"
                f"Company: {company}\n"
                f"Location: {location}\n"
                f"City: {city}\n"
                f"County: {county}\n"
                f"Latitude: {latitude if latitude is not None else 'unknown'}\n"
                f"Longitude: {longitude if longitude is not None else 'unknown'}\n"
                f"Employment: {int(employment) if employment is not None else 'unknown'}"
            ),
        }

        for chunk_type, chunk_text in chunk_templates.items():
            records.append(
                {
                    **base,
                    "chunk_id": f"{company_slug}:{row_idx}:{chunk_type}",
                    "chunk_type": chunk_type,
                    "chunk_text": chunk_text.strip(),
                }
            )
    return records


def _hash_embed_one(text: str, dim: int = EMBED_DIMENSION) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())

    for token in tokens:
        token_hash = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        idx = token_hash % dim
        sign = 1.0 if ((token_hash >> 1) & 1) else -1.0
        vec[idx] += sign

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.astype(np.float32)


def create_embeddings(
    docs: List[str],
    model_name: str = DEFAULT_MODEL_NAME,
) -> Tuple[np.ndarray, str, str]:
    import os

    backend_pref = os.getenv("EMBEDDING_BACKEND", "hash").strip().lower()
    if backend_pref not in {"sentence-transformers", "sbert", "sentence"}:
        fallback = np.vstack([_hash_embed_one(doc) for doc in docs]).astype(np.float32)
        return fallback, "hash-fallback", "hashed-token-384"

    try:
        from sentence_transformers import SentenceTransformer

        local_only = os.getenv("EMBEDDING_LOCAL_ONLY", "true").strip().lower() == "true"
        model = SentenceTransformer(model_name, local_files_only=local_only)
        embeddings = model.encode(
            docs,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)
        return embeddings, "sentence-transformers", model_name
    except Exception as exc:  # pragma: no cover - fallback for offline environments
        print(f"[ingestion] Embedding model unavailable, using hash fallback: {exc}")
        fallback = np.vstack([_hash_embed_one(doc) for doc in docs]).astype(np.float32)
        return fallback, "hash-fallback", "hashed-token-384"


def write_duckdb(df: pd.DataFrame, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.register("df_companies", df)
        con.execute("CREATE OR REPLACE TABLE companies AS SELECT * FROM df_companies")


def write_company_chunks_duckdb(chunk_records: List[dict], db_path: Path) -> None:
    if not chunk_records:
        return
    with duckdb.connect(str(db_path)) as con:
        chunk_df = pd.DataFrame(chunk_records)
        con.register("df_company_chunks", chunk_df)
        con.execute("CREATE OR REPLACE TABLE company_chunks AS SELECT * FROM df_company_chunks")


def write_faiss(embeddings: np.ndarray, faiss_path: Path) -> None:
    faiss_path.parent.mkdir(parents=True, exist_ok=True)
    vectors = embeddings.astype(np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(faiss_path))


def write_vector_metadata(
    chunk_records: List[dict],
    vector_dim: int,
    metadata_path: Path,
    embedding_backend: str,
    embedding_model: str,
) -> None:
    payload = {
        "embedding_backend": embedding_backend,
        "embedding_model": embedding_model,
        "dimension": int(vector_dim),
        "format": "chunked-v2",
        "records": chunk_records,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def resolve_input_path(primary: Path, fallback_name: str) -> Path:
    if primary.exists():
        return primary

    fallback = PROJECT_ROOT.parent / fallback_name
    if fallback.exists():
        primary.parent.mkdir(parents=True, exist_ok=True)
        fallback_bytes = fallback.read_bytes()
        primary.write_bytes(fallback_bytes)
        return primary

    raise FileNotFoundError(f"Missing input file: {primary} (and fallback {fallback})")


def run_ingestion(
    excel_path: Path = DEFAULT_EXCEL_PATH,
    geojson_path: Path = DEFAULT_GEOJSON_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    faiss_path: Path = DEFAULT_FAISS_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
) -> None:
    excel_path = resolve_input_path(excel_path, "GNEM updated excel.xlsx")
    geojson_path = resolve_input_path(geojson_path, "Counties_Georgia.geojson")

    xls = pd.ExcelFile(excel_path)
    sheet_name = "Data" if "Data" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    df = clean_columns(df)

    if "employment" in df.columns:
        df["employment"] = (
            df["employment"]
            .astype(str)
            .str.replace(",", "", regex=False)
            .replace({"nan": None, "None": None, "": None})
        )
        df["employment"] = pd.to_numeric(df["employment"], errors="coerce")

    county_centroids = load_county_centroids(geojson_path)
    df = attach_coordinates(df, county_centroids)

    chunk_records = build_chunk_records(df)
    docs = [record["chunk_text"] for record in chunk_records]
    embeddings, backend_name, backend_model = create_embeddings(docs, model_name=model_name)

    write_duckdb(df, db_path)
    write_company_chunks_duckdb(chunk_records, db_path)
    write_faiss(embeddings, faiss_path)
    write_vector_metadata(
        chunk_records=chunk_records,
        vector_dim=embeddings.shape[1],
        metadata_path=metadata_path,
        embedding_backend=backend_name,
        embedding_model=backend_model,
    )

    print(f"[ingestion] Rows ingested: {len(df)}")
    print(f"[ingestion] Chunks indexed: {len(chunk_records)}")
    print(f"[ingestion] DuckDB written: {db_path}")
    print(f"[ingestion] FAISS written: {faiss_path}")
    print(f"[ingestion] Metadata written: {metadata_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest GNEM Excel data into DuckDB + FAISS.")
    parser.add_argument("--excel", type=Path, default=DEFAULT_EXCEL_PATH, help="Path to GNEM Excel file.")
    parser.add_argument("--geojson", type=Path, default=DEFAULT_GEOJSON_PATH, help="Path to Georgia counties GeoJSON.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Output DuckDB path.")
    parser.add_argument("--faiss", type=Path, default=DEFAULT_FAISS_PATH, help="Output FAISS index path.")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="Output vector metadata JSON path.",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="Embedding model name.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ingestion(
        excel_path=args.excel,
        geojson_path=args.geojson,
        db_path=args.db,
        faiss_path=args.faiss,
        metadata_path=args.metadata,
        model_name=args.model,
    )
