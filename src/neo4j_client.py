"""
Neo4j Database Client Utility for Project FinSight.
Author: Antigravity Pair Programmer
Date: June 12, 2026

This module provides a robust, thread-safe Neo4j database client class (`Neo4jClient`)
designed specifically to operate within resource-constrained environments (e.g., 2GB heap caps).

Memory Optimization Mechanisms Implemented:
1. Batch Uploading: Splits massive lists of updates into tiny transaction slices (using UNWIND).
2. Explicit Session & Tx Disposal: Closes sessions immediately after queries execute.
3. Eager Data Extraction: Translates raw cursor records into list of dictionaries immediately, 
   then discards the query handle resources using `consume()`.
4. Batch Deletes: Clears data nodes incrementally to avoid full database locking and heap spikes.
5. Parameterized Queries: Ensures Neo4j reuses cached query execution plans instead of 
   exhausting heap compilation buffers.
"""

import os
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError

# Set up logging
logger = logging.getLogger("finsight.neo4j_client")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class Neo4jClient:
    """
    Client wrapper for Neo4j Database operations designed for Project FinSight.
    Encapsulates connection lifecycle, transaction execution, batch processing, 
    safe schema setups, and hybrid RAG retrieval query logic.
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ):
        """
        Initializes the client. Credentials fall back to environment variables.
        
        Args:
            uri: bolt or neo4j URI string
            user: Database username
            password: Database password
        """
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "password")
        self._driver = None
        self.connect()

    def connect(self) -> None:
        """
        Initializes the Neo4j GraphDatabase driver.
        Configures connection pooling and lifetimes optimized for memory and stability.
        """
        try:
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
                max_connection_lifetime=30 * 60,  # 30 minutes
                max_connection_pool_size=50,
                keep_alive=True
            )
            self.verify_connectivity()
            logger.info("Successfully connected to Neo4j database.")
        except Exception as e:
            logger.error(f"Failed to establish Neo4j connection at {self.uri}: {e}")
            raise

    def verify_connectivity(self) -> None:
        """
        Verifies connectivity and credentials with the Neo4j database server.
        """
        if not self._driver:
            raise RuntimeError("Neo4j driver is not initialized.")
        try:
            self._driver.verify_connectivity()
        except Exception as e:
            logger.error(f"Connectivity check failed: {e}")
            raise

    def close(self) -> None:
        """
        Closes the Neo4j driver connection pool.
        """
        if self._driver:
            try:
                self._driver.close()
                logger.info("Closed Neo4j driver connection pool.")
            except Exception as e:
                logger.error(f"Error while closing driver: {e}")
            finally:
                self._driver = None

    def __enter__(self) -> "Neo4jClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def execute_read(
        self, query: str, parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Executes a read query in a transaction function.
        Eagerly consumes records and releases connection handles immediately.
        
        Args:
            query: Cypher query string
            parameters: Dictionary of query parameters
        Returns:
            List of dictionaries containing record values
        """
        if not self._driver:
            raise RuntimeError("Neo4j client is not connected.")

        def _read_tx(tx):
            result = tx.run(query, parameters or {})
            records = [record.data() for record in result]
            return records

        with self._driver.session() as session:
            return session.execute_read(_read_tx)

    def execute_write(
        self, query: str, parameters: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        Executes a write query in a transaction function.
        Consumes the result metadata to ensure it releases resource handles on the server.
        
        Args:
            query: Cypher query string
            parameters: Dictionary of query parameters
        Returns:
            Result summary metadata
        """
        if not self._driver:
            raise RuntimeError("Neo4j client is not connected.")

        def _write_tx(tx):
            result = tx.run(query, parameters or {})
            summary = result.consume()
            return summary

        with self._driver.session() as session:
            return session.execute_write(_write_tx)

    def execute_batch_write(
        self,
        query: str,
        data_list: List[Dict[str, Any]],
        batch_size: int = 250,
        param_name: str = "batch"
    ) -> int:
        """
        Executes a write query in batches to avoid overwhelming the Neo4j heap.
        The Cypher query must use: UNWIND $[param_name] AS row
        
        Args:
            query: Cypher query string containing UNWIND
            data_list: List of dictionaries to pass as batch elements
            batch_size: Number of items to process in a single transaction
            param_name: The name of the parameter representing the batch in the query
        Returns:
            Total count of processed elements
        """
        if not self._driver:
            raise RuntimeError("Neo4j client is not connected.")

        if not data_list:
            return 0

        total_processed = 0
        for i in range(0, len(data_list), batch_size):
            batch = data_list[i : i + batch_size]

            def _batch_tx(tx):
                result = tx.run(query, {param_name: batch})
                summary = result.consume()
                return summary

            with self._driver.session() as session:
                session.execute_write(_batch_tx)

            total_processed += len(batch)
            logger.debug(f"Batch progress: {total_processed}/{len(data_list)} items processed.")

        logger.info(f"Batch write completed: {total_processed} items written.")
        return total_processed

    def clear_database_safely(self, batch_size: int = 1000) -> int:
        """
        Clears all nodes and relationships from the database in incremental batches.
        Avoids heap exhaustion (OutOfMemoryError) under strict 2GB heap cap.
        
        Args:
            batch_size: Number of nodes to detach delete in each transaction slice
        Returns:
            Total count of deleted nodes
        """
        if not self._driver:
            raise RuntimeError("Neo4j client is not connected.")

        total_deleted = 0
        # Cypher query to detach delete in limited batches
        query = """
        MATCH (n)
        WITH n LIMIT $batch_size
        DETACH DELETE n
        RETURN count(n) AS deleted_count
        """

        logger.info("Initiating memory-safe database purge...")
        while True:
            def _delete_tx(tx):
                result = tx.run(query, {"batch_size": batch_size})
                record = result.single()
                return record["deleted_count"] if record else 0

            with self._driver.session() as session:
                deleted = session.execute_write(_delete_tx)

            if deleted == 0:
                break

            total_deleted += deleted
            logger.info(f"Safely deleted {deleted} nodes in current batch. Total deleted: {total_deleted}")

        logger.info(f"Database purge complete. Total nodes removed: {total_deleted}")
        return total_deleted

    def initialize_schema(
        self, vector_dimensions: int = 768, similarity_function: str = "cosine"
    ) -> None:
        """
        Configures necessary Neo4j constraints and indexes for Project FinSight.
        Ensures indexed lookups to keep memory usage low during query execution.
        
        Args:
            vector_dimensions: Dimensions of chunk embedding vectors (default: 768 for FinBERT/Nomic)
            similarity_function: Similarity calculation metric (default: 'cosine')
        """
        logger.info("Initializing Neo4j schema (constraints and indexes)...")

        # 1. Unique Constraints
        constraints = [
            "CREATE CONSTRAINT company_ticker_unique IF NOT EXISTS FOR (c:Company) REQUIRE c.ticker IS UNIQUE",
            "CREATE CONSTRAINT filing_accession_unique IF NOT EXISTS FOR (f:Filing) REQUIRE f.accessionNumber IS UNIQUE",
            "CREATE CONSTRAINT section_id_unique IF NOT EXISTS FOR (s:Section) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE"
        ]

        for constraint in constraints:
            try:
                self.execute_write(constraint)
                name = constraint.split("CONSTRAINT ")[1].split(" IF")[0]
                logger.info(f"Configured Unique Constraint: {name}")
            except Exception as e:
                logger.warning(f"Failed to create constraint ({constraint}): {e}")

        # 2. Vector Index
        vector_index_query = f"""
        CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS
        FOR (c:Chunk) ON (c.embedding)
        OPTIONS {{indexConfig: {{
          `vector.dimensions`: {vector_dimensions},
          `vector.similarity_function`: '{similarity_function}'
        }}}}
        """
        try:
            self.execute_write(vector_index_query)
            logger.info(f"Vector index 'chunk_embedding' (dims={vector_dimensions}, sim={similarity_function}) verified.")
        except Exception as e:
            logger.error(f"Failed to create vector index: {e}")
            raise

        # 3. Full-Text Indexes
        fulltext_indexes = [
            "CREATE FULLTEXT INDEX chunk_text_index IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]",
            "CREATE FULLTEXT INDEX entity_name_index IF NOT EXISTS FOR (e:Entity) ON EACH [e.name]"
        ]
        for ft_index in fulltext_indexes:
            try:
                self.execute_write(ft_index)
                name = ft_index.split("INDEX ")[1].split(" IF")[0]
                logger.info(f"Configured Full-text Index: {name}")
            except Exception as e:
                logger.warning(f"Failed to create full-text index ({ft_index}): {e}")

    def upsert_company(
        self, ticker: str, cik: str, industry_sector: str, name: Optional[str] = None,
        source_dataset: str = "khaihernlow/financial-reports-sec", ingested_at: Optional[str] = None
    ) -> None:
        """
        Upserts a Company node.
        
        Args:
            ticker: Stock ticker symbol (e.g. AAPL)
            cik: SEC Central Index Key string
            industry_sector: Industry division category
            name: Full company name (optional)
            source_dataset: Origin database identifier
            ingested_at: ISO-8601 UTC timestamp
        """
        if not ingested_at:
            ingested_at = datetime.utcnow().isoformat()
        query = """
        MERGE (c:Company {ticker: $ticker})
        SET c.cik = $cik,
            c.industry_sector = $industry_sector,
            c.name = COALESCE($name, c.name, $ticker),
            c.source_dataset = $source_dataset,
            c.ingested_at = $ingested_at
        """
        self.execute_write(query, {
            "ticker": ticker.upper(),
            "cik": cik,
            "industry_sector": industry_sector,
            "name": name,
            "source_dataset": source_dataset,
            "ingested_at": ingested_at
        })

    def upsert_filing(
        self, ticker: str, accession_number: str, filing_date: str, form_type: str, year: int,
        source_dataset: str = "khaihernlow/financial-reports-sec", ingested_at: Optional[str] = None
    ) -> None:
        """
        Upserts a Filing node and associates it with its parent Company.
        
        Args:
            ticker: Parent company stock ticker
            accession_number: SEC accession identifier
            filing_date: Ingestion/Filing date string (YYYY-MM-DD)
            form_type: filing type (e.g. '10-K', '10-Q')
            year: Fiscal/Report year
            source_dataset: Origin database identifier
            ingested_at: ISO-8601 UTC timestamp
        """
        if not ingested_at:
            ingested_at = datetime.utcnow().isoformat()
        query = """
        MATCH (c:Company {ticker: $ticker})
        MERGE (f:Filing {accessionNumber: $accession_number})
        SET f.filingDate = $filing_date,
            f.formType = $form_type,
            f.year = toInteger($year),
            f.source_dataset = $source_dataset,
            f.ingested_at = $ingested_at
        MERGE (c)-[:HAS_FILING]->(f)
        """
        self.execute_write(query, {
            "ticker": ticker.upper(),
            "accession_number": accession_number,
            "filing_date": filing_date,
            "form_type": form_type,
            "year": year,
            "source_dataset": source_dataset,
            "ingested_at": ingested_at
        })

    def upsert_section(
        self, accession_number: str, item: str, year: int, raw_text_char_length: int,
        source_dataset: str = "khaihernlow/financial-reports-sec", ingested_at: Optional[str] = None
    ) -> str:
        """
        Upserts a Section node (e.g. MD&A Item 7) and links it to the parent Filing.
        
        Args:
            accession_number: Parent SEC accession number
            item: Item section code (e.g. '1A', '7')
            year: Filing report year
            raw_text_char_length: Total character length of section text
            source_dataset: Origin database identifier
            ingested_at: ISO-8601 UTC timestamp
        Returns:
            The unique section ID generated deterministically.
        """
        section_id = f"{accession_number}_{item}"
        if not ingested_at:
            ingested_at = datetime.utcnow().isoformat()
        query = """
        MATCH (f:Filing {accessionNumber: $accession_number})
        MERGE (s:Section {id: $section_id})
        SET s.item = $item,
            s.year = toInteger($year),
            s.charLength = toInteger($char_length),
            s.source_dataset = $source_dataset,
            s.ingested_at = $ingested_at
        MERGE (f)-[:HAS_SECTION]->(s)
        """
        self.execute_write(query, {
            "accession_number": accession_number,
            "section_id": section_id,
            "item": item,
            "year": year,
            "char_length": raw_text_char_length,
            "source_dataset": source_dataset,
            "ingested_at": ingested_at
        })
        return section_id

    def upsert_chunks_batch(
        self, section_id: str, chunks_data: List[Dict[str, Any]], batch_size: int = 250,
        source_dataset: str = "khaihernlow/financial-reports-sec", ingested_at: Optional[str] = None
    ) -> int:
        """
        Batch-persists Chunk nodes and connects them to their parent Section.
        
        Args:
            section_id: Unique target Section ID
            chunks_data: List of chunk data dicts with keys:
                         ['index', 'text', 'embedding' (optional), 
                          'sentiment_label' (optional), 'sentiment_score' (optional),
                          'sentiment_pos' (optional), 'sentiment_neg' (optional),
                          'sentiment_neu' (optional), 'sentiment_confidence' (optional)]
            batch_size: Number of chunks per transaction slice
            source_dataset: Origin database identifier
            ingested_at: ISO-8601 UTC timestamp
        Returns:
            Total number of chunks loaded
        """
        if not ingested_at:
            ingested_at = datetime.utcnow().isoformat()
        enriched_data = []
        for chunk in chunks_data:
            enriched_chunk = {
                "id": f"{section_id}_{chunk['index']}",
                "index": chunk["index"],
                "text": chunk["text"],
                "embedding": chunk.get("embedding"),
                "sentiment_label": chunk.get("sentiment_label"),
                "sentiment_score": chunk.get("sentiment_score"),
                "sentiment_pos": chunk.get("sentiment_pos"),
                "sentiment_neg": chunk.get("sentiment_neg"),
                "sentiment_neu": chunk.get("sentiment_neu"),
                "sentiment_confidence": chunk.get("sentiment_confidence"),
                "source_dataset": source_dataset,
                "ingested_at": ingested_at
            }
            enriched_data.append(enriched_chunk)

        query = """
        MATCH (s:Section {id: $section_id})
        UNWIND $batch AS row
        MERGE (c:Chunk {id: row.id})
        SET c.index = toInteger(row.index),
            c.text = row.text,
            c.embedding = row.embedding,
            c.sentiment_label = row.sentiment_label,
            c.sentiment_score = toFloat(row.sentiment_score),
            c.sentiment_pos = toFloat(row.sentiment_pos),
            c.sentiment_neg = toFloat(row.sentiment_neg),
            c.sentiment_neu = toFloat(row.sentiment_neu),
            c.sentiment_confidence = toFloat(row.sentiment_confidence),
            c.source_dataset = row.source_dataset,
            c.ingested_at = row.ingested_at
        MERGE (s)-[:HAS_CHUNK]->(c)
        """

        total_processed = 0
        for i in range(0, len(enriched_data), batch_size):
            batch = enriched_data[i : i + batch_size]

            def _batch_tx(tx):
                result = tx.run(query, {"section_id": section_id, "batch": batch})
                summary = result.consume()
                return summary

            with self._driver.session() as session:
                session.execute_write(_batch_tx)
            total_processed += len(batch)

        logger.info(f"Persisted {total_processed} chunks for Section {section_id}.")
        return total_processed

    def link_chronological_sections(
        self, ticker: str, item: str, year_start: int, year_end: int, cosine_distance: float
    ) -> None:
        """
        Builds a directional chronological link representing drift from one year's section to the next.
        
        Args:
            ticker: Company ticker code
            item: Filing section item (e.g. '7')
            year_start: Base year
            year_end: Subsequent year
            cosine_distance: Computed semantic distance (drift)
        """
        query = """
        MATCH (c:Company {ticker: $ticker})-[:HAS_FILING]->(f1:Filing {year: toInteger($year_start)})-[:HAS_SECTION]->(s1:Section {item: $item})
        MATCH (c)-[:HAS_FILING]->(f2:Filing {year: toInteger($year_end)})-[:HAS_SECTION]->(s2:Section {item: $item})
        MERGE (s1)-[r:EVOLVED_TO]->(s2)
        SET r.cosine_distance = toFloat($cosine_distance)
        """
        self.execute_write(query, {
            "ticker": ticker.upper(),
            "item": item,
            "year_start": year_start,
            "year_end": year_end,
            "cosine_distance": cosine_distance
        })
        logger.info(f"Connected Section {item} ({year_start} -> {year_end}) for {ticker} with drift {cosine_distance:.4f}")

    def upsert_entity(
        self, name: str, entity_type: str,
        source_dataset: str = "khaihernlow/financial-reports-sec", ingested_at: Optional[str] = None
    ) -> str:
        """
        Upserts an extracted named entity into the graph.
        
        Args:
            name: Extracted entity name (e.g. 'JetBlue', 'Chapter 11')
            entity_type: Category (e.g. 'ORG', 'LAW', 'PRODUCT')
            source_dataset: Origin database identifier
            ingested_at: ISO-8601 UTC timestamp
        Returns:
            The generated unique entity ID
        """
        entity_id = f"{name.strip().lower()}_{entity_type.strip().lower()}"
        if not ingested_at:
            ingested_at = datetime.utcnow().isoformat()
        query = """
        MERGE (e:Entity {id: $entity_id})
        SET e.name = $name,
            e.type = $entity_type,
            e.source_dataset = $source_dataset,
            e.ingested_at = $ingested_at
        """
        self.execute_write(query, {
            "entity_id": entity_id,
            "name": name.strip(),
            "entity_type": entity_type.strip(),
            "source_dataset": source_dataset,
            "ingested_at": ingested_at
        })
        return entity_id

    def associate_chunk_with_entity(self, chunk_id: str, entity_id: str) -> None:
        """
        Creates a HAS_ENTITY relationship between a Chunk and an Entity.
        """
        query = """
        MATCH (c:Chunk {id: $chunk_id})
        MATCH (e:Entity {id: $entity_id})
        MERGE (c)-[:HAS_ENTITY]->(e)
        """
        self.execute_write(query, {"chunk_id": chunk_id, "entity_id": entity_id})

    def associate_chunks_with_entities_batch(
        self, associations: List[Dict[str, str]], batch_size: int = 250
    ) -> int:
        """
        Batch associates chunks with entities to respect heap caps.
        
        Args:
            associations: List of dicts, each with keys ['chunk_id', 'entity_id']
            batch_size: Association rows per transaction slice
        """
        query = """
        UNWIND $batch AS row
        MATCH (c:Chunk {id: row.chunk_id})
        MATCH (e:Entity {id: row.entity_id})
        MERGE (c)-[:HAS_ENTITY]->(e)
        """
        return self.execute_batch_write(query, associations, batch_size=batch_size)

    def hybrid_search(
        self,
        query_embedding: List[float],
        search_query: str,
        ticker: Optional[str] = None,
        year: Optional[int] = None,
        item: Optional[str] = None,
        k: int = 5,
        rrf_constant: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Performs a hybrid search combining vector similarity and keyword full-text matching,
        fusing them via Reciprocal Rank Fusion (RRF).
        Supports filtering by ticker, year, and section item (e.g. '1A' or '7').
        
        Args:
            query_embedding: Embedding vector of the query (list of floats)
            search_query: Raw user query string for lexical match
            ticker: Optional company ticker filter
            year: Optional fiscal year filter
            item: Optional section item filter ('1A', '7')
            k: Top K results to return
            rrf_constant: RRF constant parameter (default: 60)
        Returns:
            Fused and sorted list of matching text chunks with RRF scores
        """
        # Parse query keywords, ignoring very short words, and joining with OR
        words = [w for w in search_query.split() if len(w) > 2]
        kw_str = " OR ".join([f'"{w}"' for w in words]) if words else "*"

        # Vector query targeting Chunk nodes matching parent constraints
        vector_query = """
        CALL db.index.vector.queryNodes('chunk_embedding', $limit, $emb)
        YIELD node, score
        MATCH (node)<-[:HAS_CHUNK]-(s:Section)<-[:HAS_SECTION]-(f:Filing)<-[:HAS_FILING]-(co:Company)
        WHERE ($ticker IS NULL OR co.ticker = $ticker)
          AND ($year IS NULL OR f.year = toInteger($year))
          AND ($item IS NULL OR s.item = $item)
        RETURN node.id AS chunk_id, node.text AS text, node.index AS index, 
               s.item AS item, f.year AS year, co.ticker AS ticker, score
        """

        # Full-text query targeting Chunk nodes matching parent constraints
        fulltext_query = """
        CALL db.index.fulltext.queryNodes('chunk_text_index', $kw, {limit: $limit})
        YIELD node, score
        MATCH (node)<-[:HAS_CHUNK]-(s:Section)<-[:HAS_SECTION]-(f:Filing)<-[:HAS_FILING]-(co:Company)
        WHERE ($ticker IS NULL OR co.ticker = $ticker)
          AND ($year IS NULL OR f.year = toInteger($year))
          AND ($item IS NULL OR s.item = $item)
        RETURN node.id AS chunk_id, node.text AS text, node.index AS index, 
               s.item AS item, f.year AS year, co.ticker AS ticker, score
        """

        params = {
            "emb": query_embedding,
            "kw": kw_str,
            "ticker": ticker.upper() if ticker else None,
            "year": year,
            "item": item,
            "limit": k * 2  # Oversample to enable fusion
        }

        vector_results = []
        fulltext_results = []

        try:
            vector_results = self.execute_read(vector_query, params)
        except Exception as e:
            logger.error(f"Vector search execution failed: {e}")

        try:
            if kw_str != "*":
                fulltext_results = self.execute_read(fulltext_query, params)
        except Exception as e:
            logger.error(f"Full-text search execution failed: {e}")

        # Execute Reciprocal Rank Fusion
        rrf_scores: Dict[str, float] = {}
        chunks_by_id: Dict[str, Dict[str, Any]] = {}

        # 1. Process Vector ranks
        for rank, record in enumerate(vector_results, start=1):
            chunk_id = record["chunk_id"]
            chunks_by_id[chunk_id] = record
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (rrf_constant + rank))

        # 2. Process Full-text ranks
        for rank, record in enumerate(fulltext_results, start=1):
            chunk_id = record["chunk_id"]
            chunks_by_id[chunk_id] = record
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (rrf_constant + rank))

        # Sort combined results by RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

        fused_results = []
        for cid in sorted_ids[:k]:
            record = chunks_by_id[cid]
            record["rrf_score"] = rrf_scores[cid]
            fused_results.append(record)

        logger.info(f"Hybrid retrieval finished. Retrieved {len(fused_results)} fused chunks.")
        return fused_results

    def get_database_stats(self) -> Dict[str, Any]:
        """
        Queries and returns node/relationship counts.
        
        Returns:
            Dictionary detailing labels and relationship counts.
        """
        node_stats_query = "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count"
        rel_stats_query = "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS count"

        stats = {
            "nodes": {},
            "relationships": {},
            "total_nodes": 0,
            "total_relationships": 0
        }

        try:
            node_results = self.execute_read(node_stats_query)
            for record in node_results:
                label = record["label"] or "Unlabeled"
                count = record["count"]
                stats["nodes"][label] = count
                stats["total_nodes"] += count

            rel_results = self.execute_read(rel_stats_query)
            for record in rel_results:
                rtype = record["type"]
                count = record["count"]
                stats["relationships"][rtype] = count
                stats["total_relationships"] += count
        except Exception as e:
            logger.error(f"Failed to fetch database statistics: {e}")

        return stats
