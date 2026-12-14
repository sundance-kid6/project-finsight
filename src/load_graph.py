import os
import json
import logging
import argparse
import csv
from datetime import datetime
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer
from transformers import pipeline

from neo4j_client import Neo4jClient

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("finsight.load_graph")

# Configuration
USE_CLUSTER = os.getenv("USE_CLUSTER", "False").lower() in ("true", "1", "yes")
JSONL_INPUT_PATH = "data/interim/ingested_filings_deduped.jsonl"
TELEMETRY_OUTPUT_PATH = "data/interim/pipeline_telemetry.json"

# Company to sector mapping
TICKER_TO_SECTOR = {
    "AAPL": "Technology",
    "COST": "Consumer Defensive",
    "SAVE": "Industrials"
}

def sic_to_sector(sic_val) -> str:
    """Maps Standard Industrial Classification (SIC) code to a high-level sector name."""
    if not sic_val:
        return "Unknown Sector"
    try:
        sic = int(sic_val)
        if 100 <= sic <= 999:
            return "Agriculture, Forestry and Fishing"
        elif 1000 <= sic <= 1499:
            return "Mining & Extraction"
        elif 1500 <= sic <= 1799:
            return "Construction"
        elif 2000 <= sic <= 3999:
            if 2830 <= sic <= 2836:
                return "Healthcare"
            elif 3570 <= sic <= 3579 or 3670 <= sic <= 3679:
                return "Technology"
            return "Manufacturing"
        elif 4000 <= sic <= 4999:
            return "Utilities & Transportation"
        elif 5000 <= sic <= 5199:
            return "Wholesale Trade"
        elif 5200 <= sic <= 5999:
            return "Consumer Defensive / Retail"
        elif 6000 <= sic <= 6799:
            return "Financials"
        elif 7000 <= sic <= 8999:
            if 7370 <= sic <= 7379:
                return "Technology" # Software & IT
            elif 8000 <= sic <= 8099:
                return "Healthcare"
            return "Services"
        else:
            return "Public Administration"
    except (ValueError, TypeError):
        return "Unknown Sector"

def get_sentiment_classifier():
    if USE_CLUSTER:
        logger.info("USE_CLUSTER is True. Remote cluster endpoint would be used, but this is bypassed as per requirements.")
        return None
    
    logger.info("USE_CLUSTER is False. Initializing local ProsusAI/finbert sentiment pipeline on CPU...")
    try:
        classifier = pipeline(
            "sentiment-analysis",
            model="ProsusAI/finbert",
            device=-1
        )
        logger.info("Successfully loaded local ProsusAI/finbert pipeline.")
        return classifier
    except Exception as e:
        logger.error(f"Failed to load local ProsusAI/finbert model: {e}")
        raise e

def compute_cosine_distance(a, b):
    a = np.array(a)
    b = np.array(b)
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    similarity = dot_product / (norm_a * norm_b)
    return float(1.0 - similarity)

def main():
    parser = argparse.ArgumentParser(description="Populate Neo4j Graph Database with preprocessed filings")
    parser.add_argument("--input", default="data/interim/ingested_filings_deduped.jsonl",
                        help="Path to deduplicated JSONL filings file")
    parser.add_argument("--telemetry", default="data/interim/pipeline_telemetry.json",
                        help="Path to write telemetry logs")
    parser.add_argument("--all", action="store_true",
                        help="Process all companies in input file, overriding TICKER_TO_SECTOR filter")
    parser.add_argument("--ticker", type=str, default=None,
                        help="Process only this ticker (e.g. SAVE). Overrides TICKER_TO_SECTOR filter.")
    parser.add_argument("--cik", type=str, default=None,
                        help="Process only this CIK (10-digit, zero-padded). Overrides TICKER_TO_SECTOR filter.")
    parser.add_argument("--auto-select-dropout", action="store_true",
                        help="Auto-select the first company in the input JSONL that is NOT a current S&P 500 "
                             "member (i.e., not in --current-members-csv). Useful for dropout testing.")
    parser.add_argument("--current-members-csv", type=str, default="data/sp500_companies.csv",
                        help="CSV of current S&P 500 members used for dropout detection "
                             "(default: data/sp500_companies.csv). Expects a 'CIK' column.")
    parser.add_argument("--max-filings", type=int, default=None,
                        help="Cap the number of 10-K filings processed per company. "
                             "Useful for fast smoke-tests (e.g. --max-filings 2). "
                             "Default: no limit (process all filings).")
    args = parser.parse_args()

    # 1. Initialize Clients and Models
    logger.info("Initializing Neo4j Client...")
    db = Neo4jClient()
    
    logger.info("Dropping existing vector index if any to adjust dimensions...")
    try:
        db.execute_write("DROP INDEX chunk_embedding IF EXISTS")
    except Exception as e:
        logger.warning(f"Failed to drop vector index (might not exist): {e}")
        
    # Re-initialize schema with 384 dimensions for all-MiniLM-L6-v2
    db.initialize_schema(vector_dimensions=384)
    
    logger.info("Loading local embedding model...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    logger.info("Loading spaCy model...")
    nlp = spacy.load("en_core_web_sm")
    
    classifier = get_sentiment_classifier()
    
    # 2. Setup Telemetry Collectors
    telemetry = {
        "n_companies": 0,
        "n_filings": 0,
        "n_sections": 0,
        "n_chunks_input": 0,
        "n_chunks_scored": 0,
        "n_chunks_unscored": 0,
        "n_entities": 0,
        "n_edges_has_entity": 0,
        "n_edges_evolved_to": 0
    }
    
    # Source dataset identifier
    SOURCE_DATASET = "khaihernlow/financial-reports-sec"
    
    # Check if input file exists
    if not os.path.exists(args.input):
        logger.error(f"Input file not found at {args.input}")
        return
        
    logger.info(f"Reading filings from {args.input}...")
    with open(args.input, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # ── Determine processing filter ─────────────────────────────────────────────
    # process_mode: "all" | "ciks" | "tickers" | "default" (TICKER_TO_SECTOR)
    process_mode    = "default"
    process_ciks: set    = set()
    process_tickers: set = set()

    if args.all:
        process_mode = "all"
        logger.info("Mode: ALL companies in JSONL will be processed.")

    elif args.cik:
        process_mode = "ciks"
        process_ciks = {args.cik.zfill(10)}
        logger.info(f"Mode: Single CIK filter → {process_ciks}")

    elif args.ticker:
        process_mode = "tickers"
        process_tickers = {args.ticker.upper()}
        logger.info(f"Mode: Single ticker filter → {process_tickers}")

    elif args.auto_select_dropout:
        # Load current S&P 500 member CIKs from sp500_companies.csv
        current_ciks: set = set()
        if os.path.exists(args.current_members_csv):
            with open(args.current_members_csv, encoding="utf-8-sig") as cf:
                for row in csv.DictReader(cf):
                    row_lower = {k.strip().lower(): v.strip() for k, v in row.items() if k}
                    cik_val = row_lower.get("cik")
                    if cik_val:
                        current_ciks.add(cik_val.zfill(10))
            logger.info(
                f"Loaded {len(current_ciks)} current S&P 500 member CIKs "
                f"from {args.current_members_csv}"
            )
        else:
            logger.warning(
                f"Current members CSV not found: {args.current_members_csv} "
                f"— dropout detection disabled, falling back to default filter."
            )

        # Scan JSONL for the first company whose CIK is NOT in current S&P 500
        dropout_found = False
        for raw_line in lines:
            if not raw_line.strip():
                continue
            candidate = json.loads(raw_line)
            candidate_cik    = candidate.get("cik", "").zfill(10)
            candidate_tickers = candidate.get("tickers") or []
            candidate_ticker  = candidate_tickers[0].upper() if candidate_tickers else None
            candidate_name    = candidate.get("name", "Unknown")
            if candidate_cik not in current_ciks:
                process_mode = "ciks"
                process_ciks = {candidate_cik}
                dropout_found = True
                logger.info(
                    f"Auto-selected dropout company: '{candidate_name}' "
                    f"(CIK: {candidate_cik}, Ticker: {candidate_ticker})"
                )
                break

        if not dropout_found:
            logger.warning(
                "No dropout company found — every entry in the JSONL is a current S&P 500 member. "
                "Falling back to default TICKER_TO_SECTOR filter."
            )

    else:
        process_mode = "default"
        logger.info(f"Mode: Default TICKER_TO_SECTOR filter {set(TICKER_TO_SECTOR.keys())}")

    # Set run-wide ingested_at
    ingested_at = datetime.utcnow().isoformat()

    # We will collect section embeddings to compute chronological drift at the end
    # Structure: section_embeddings[ticker][item][year] = embedding_vector
    section_embeddings = {}

    for line in lines:
        if not line.strip():
            continue
        comp_data = json.loads(line)

        # ── Company filter ───────────────────────────────────────────────────
        tickers_list = comp_data.get("tickers") or []
        ticker = tickers_list[0].upper() if tickers_list else None
        cik    = comp_data.get("cik", "").zfill(10)
        name   = comp_data.get("name", "")

        if process_mode == "all":
            pass  # process every company
        elif process_mode == "ciks":
            if cik not in process_ciks:
                continue
        elif process_mode == "tickers":
            if ticker is None or ticker not in process_tickers:
                continue
        else:  # default: TICKER_TO_SECTOR
            if ticker is None or ticker not in TICKER_TO_SECTOR:
                continue

        # Derive a ticker identifier if the record has none (some historical dropout records)
        if not ticker:
            ticker = f"CIK{cik}"

        # Determine sector (prefer hardcoded map, fall back to SIC code lookup)
        sector = TICKER_TO_SECTOR.get(ticker)
        if not sector:
            sic_code = comp_data.get("sic", "")
            sector = sic_to_sector(sic_code)
        
        logger.info(f"Processing company: {ticker} (CIK: {cik}, Sector: {sector})")
        db.upsert_company(ticker, cik, sector, name, SOURCE_DATASET, ingested_at)
        telemetry["n_companies"] += 1
        
        section_embeddings[ticker] = {"1A": {}, "7": {}}
        
        # Process filings
        filings = comp_data.get("filings", [])
        filings_loaded = 0
        for filing in filings:
            form = filing.get("form")
            if form != "10-K":
                continue

            # Respect --max-filings cap for smoke-test runs
            if args.max_filings is not None and filings_loaded >= args.max_filings:
                logger.info(f"  --max-filings={args.max_filings} reached for {ticker}. Stopping early.")
                break
                
            filing_date = filing.get("filing_date")
            report_date = filing.get("report_date")
            year = int(filing_date[:4])
            
            # Deterministic unique accession number
            accession_number = f"{cik}-{filing_date.replace('-', '')}-{form}"
            
            logger.info(f"  Upserting filing: {form} ({year}) - Accession: {accession_number}")
            db.upsert_filing(ticker, accession_number, filing_date, form, year, SOURCE_DATASET, ingested_at)
            telemetry["n_filings"] += 1
            
            # Process Item 1A and Item 7
            for item_key, item_name in [("item_1a", "1A"), ("item_7", "7")]:
                item_data = filing.get(item_key, {})
                text = item_data.get("text", "").strip()
                if not text:
                    continue
                    
                logger.info(f"    Processing Section {item_name} (Length: {len(text)})")
                section_id = db.upsert_section(accession_number, item_name, year, len(text), SOURCE_DATASET, ingested_at)
                telemetry["n_sections"] += 1
                
                # Split text into chunks using the [CHUNK_BOUNDARY] delimiter
                chunks_text = [c.strip() for c in text.split(" [CHUNK_BOUNDARY] ") if c.strip()]
                chunks_list = []
                associations = []
                
                # Compute section-level embedding using the whole text
                sec_emb = embed_model.encode(text[:8000])
                section_embeddings[ticker][item_name][year] = sec_emb
                
                for idx, chunk_text in enumerate(chunks_text):
                    telemetry["n_chunks_input"] += 1
                    
                    # Sentiment classification via FinBERT
                    sentiment_label = "UNSCORED"
                    sentiment_score = 0.0
                    sentiment_pos = 0.0
                    sentiment_neg = 0.0
                    sentiment_neu = 0.0
                    sentiment_confidence = 0.0
                    
                    if classifier:
                        try:
                            # Pass max_length=512, truncation=True to prevent sequence limit errors
                            res = classifier(chunk_text, max_length=512, truncation=True)[0]
                            sentiment_label = res["label"].upper()
                            sentiment_confidence = float(res["score"])
                            
                            # Convert label and confidence to individual scores
                            if sentiment_label == "POSITIVE":
                                sentiment_score = sentiment_confidence
                                sentiment_pos = sentiment_confidence
                                sentiment_neg = 0.0
                                sentiment_neu = 1.0 - sentiment_confidence
                            elif sentiment_label == "NEGATIVE":
                                sentiment_score = -sentiment_confidence
                                sentiment_pos = 0.0
                                sentiment_neg = sentiment_confidence
                                sentiment_neu = 1.0 - sentiment_confidence
                            else: # NEUTRAL
                                sentiment_score = 0.0
                                sentiment_pos = 0.0
                                sentiment_neg = 0.0
                                sentiment_neu = sentiment_confidence
                                
                            telemetry["n_chunks_scored"] += 1
                        except Exception as e:
                            logger.error(f"Error classifying chunk sentiment: {e}")
                            telemetry["n_chunks_unscored"] += 1
                    else:
                        telemetry["n_chunks_unscored"] += 1
                        
                    # Compute chunk embedding
                    chunk_emb = embed_model.encode(chunk_text).tolist()
                    
                    chunk_data = {
                        "index": idx,
                        "text": chunk_text,
                        "embedding": chunk_emb,
                        "sentiment_label": sentiment_label,
                        "sentiment_score": sentiment_score,
                        "sentiment_pos": sentiment_pos,
                        "sentiment_neg": sentiment_neg,
                        "sentiment_neu": sentiment_neu,
                        "sentiment_confidence": sentiment_confidence
                    }
                    chunks_list.append(chunk_data)
                    
                    # Extract entities using spaCy
                    chunk_id = f"{section_id}_{idx}"
                    doc = nlp(chunk_text)
                    for ent in doc.ents:
                        if ent.label_ in ("ORG", "DATE"):
                            ent_name = ent.text.strip()
                            ent_type = ent.label_
                            if not ent_name or len(ent_name) > 100:
                                continue
                            # Upsert Entity node
                            entity_id = db.upsert_entity(ent_name, ent_type, SOURCE_DATASET, ingested_at)
                            telemetry["n_entities"] += 1
                            
                            # Queue relationship
                            associations.append({
                                "chunk_id": chunk_id,
                                "entity_id": entity_id
                            })
                            telemetry["n_edges_has_entity"] += 1
                            
                # Batch upsert chunks for the section
                db.upsert_chunks_batch(section_id, chunks_list, source_dataset=SOURCE_DATASET, ingested_at=ingested_at)
                
                # Batch associate chunks with entities
                if associations:
                    db.associate_chunks_with_entities_batch(associations)

            filings_loaded += 1
                    
    # 3. Create chronological evolved links
    logger.info("Creating chronological evolved links between sections...")
    for ticker, items in section_embeddings.items():
        for item_name, years in items.items():
            sorted_years = sorted(years.keys())
            for i in range(len(sorted_years) - 1):
                y1 = sorted_years[i]
                y2 = sorted_years[i+1]
                emb1 = years[y1]
                emb2 = years[y2]
                
                dist = compute_cosine_distance(emb1, emb2)
                db.link_chronological_sections(ticker, item_name, y1, y2, dist)
                telemetry["n_edges_evolved_to"] += 1
                
    # 4. Save Telemetry
    logger.info(f"Saving telemetry log to {args.telemetry}...")
    # Ensure parent dir exists
    os.makedirs(os.path.dirname(args.telemetry), exist_ok=True)
    with open(args.telemetry, "w", encoding="utf-8") as tf:
        json.dump(telemetry, tf, indent=2)
        
    logger.info("Graph population completed successfully!")
    logger.info(f"Telemetry summary: {telemetry}")

if __name__ == "__main__":
    main()
