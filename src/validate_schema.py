import sys
import logging
from neo4j_client import Neo4jClient

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("finsight.validate_schema")

def main():
    logger.info("Starting Ontology Schema Validation Audit...")
    db = Neo4jClient()

    # Define the checks
    checks = [
        {
            "id": "V-01",
            "label": "Company Node Integrity",
            "query": """
            MATCH (c:Company)
            WHERE c.ticker IS NULL 
               OR c.cik IS NULL 
               OR c.name IS NULL 
               OR c.industry_sector IS NULL 
               OR c.source_dataset IS NULL 
               OR c.ingested_at IS NULL
            RETURN id(c) AS elementId, c.ticker AS identifier
            """
        },
        {
            "id": "V-02",
            "label": "Filing Node Integrity",
            "query": """
            MATCH (f:Filing)
            WHERE f.accessionNumber IS NULL 
               OR f.filingDate IS NULL 
               OR f.formType IS NULL 
               OR f.year IS NULL 
               OR f.source_dataset IS NULL 
               OR f.ingested_at IS NULL
            RETURN id(f) AS elementId, f.accessionNumber AS identifier
            """
        },
        {
            "id": "V-03",
            "label": "Section Node Integrity",
            "query": """
            MATCH (s:Section)
            WHERE s.id IS NULL 
               OR s.item IS NULL 
               OR s.year IS NULL 
               OR s.charLength IS NULL 
               OR s.source_dataset IS NULL 
               OR s.ingested_at IS NULL
            RETURN id(s) AS elementId, s.id AS identifier
            """
        },
        {
            "id": "V-04",
            "label": "Chunk Node Integrity",
            "query": """
            MATCH (c:Chunk)
            WHERE c.id IS NULL 
               OR c.index IS NULL 
               OR c.text IS NULL 
               OR c.sentiment_label IS NULL 
               OR c.sentiment_score IS NULL 
               OR c.sentiment_confidence IS NULL 
               OR c.source_dataset IS NULL 
               OR c.ingested_at IS NULL
            RETURN id(c) AS elementId, c.id AS identifier
            """
        },
        {
            "id": "V-05",
            "label": "Entity Node Integrity",
            "query": """
            MATCH (e:Entity)
            WHERE e.id IS NULL 
               OR e.name IS NULL 
               OR e.type IS NULL 
               OR e.source_dataset IS NULL 
               OR e.ingested_at IS NULL
            RETURN id(e) AS elementId, e.id AS identifier
            """
        },
        {
            "id": "V-06",
            "label": "EVOLVED_TO Edge Integrity",
            "query": """
            MATCH ()-[r:EVOLVED_TO]->()
            WHERE r.cosine_distance IS NULL
            RETURN id(r) AS elementId, 'EVOLVED_TO' AS identifier
            """
        },
        {
            "id": "V-07",
            "label": "Orphan Chunk Check",
            "query": """
            MATCH (c:Chunk)
            WHERE NOT ()-[:HAS_CHUNK]->(c)
            RETURN id(c) AS elementId, c.id AS identifier
            """
        },
        {
            "id": "V-08",
            "label": "Orphan Section Check",
            "query": """
            MATCH (s:Section)
            WHERE NOT ()-[:HAS_SECTION]->(s)
            RETURN id(s) AS elementId, s.id AS identifier
            """
        }
    ]

    failed_checks = 0

    for check in checks:
        check_id = check["id"]
        label = check["label"]
        query = check["query"]

        logger.info(f"Running {check_id} — {label}...")
        try:
            records = db.execute_read(query)
            violations_count = len(records)
            
            if violations_count > 0:
                logger.error(f"❌ {check_id} — {label} FAILED: Found {violations_count} violations!")
                # Print first 10 violations as sample
                sample = records[:10]
                logger.error(f"   Sample violating elements (max 10): {sample}")
                failed_checks += 1
            else:
                logger.info(f"✅ {check_id} — {label} PASSED")
        except Exception as e:
            logger.error(f"💥 Error executing {check_id}: {e}")
            failed_checks += 1

    total_checks = len(checks)
    passed_checks = total_checks - failed_checks

    if failed_checks > 0:
        logger.error(f"❌ Schema Validation: FAILED ({passed_checks}/{total_checks} checks passed)")
        sys.exit(1)
    else:
        logger.info(f"✅ Schema Validation: PASSED ({passed_checks}/{total_checks} checks passed)")
        sys.exit(0)

if __name__ == "__main__":
    main()
