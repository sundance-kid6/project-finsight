import os
import json
import logging
import plotly.graph_objects as go

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("finsight.pipeline_sankey")

TELEMETRY_PATH = "data/interim/pipeline_telemetry.json"
OUTPUT_HTML = "reports/figures/pipeline_sankey.html"
OUTPUT_PNG = "reports/figures/pipeline_sankey.png"

def main():
    logger.info("Generating Ingestion Pipeline Sankey Diagram...")
    
    if not os.path.exists(TELEMETRY_PATH):
        logger.error(f"Telemetry file not found at {TELEMETRY_PATH}. Run load_graph.py first.")
        return
        
    with open(TELEMETRY_PATH, "r", encoding="utf-8") as f:
        telemetry = json.load(f)
        
    # Extract metrics
    n_companies = telemetry.get("n_companies", 0)
    n_filings = telemetry.get("n_filings", 0)
    n_sections = telemetry.get("n_sections", 0)
    n_chunks_input = telemetry.get("n_chunks_input", 0)
    n_chunks_scored = telemetry.get("n_chunks_scored", 0)
    n_chunks_unscored = telemetry.get("n_chunks_unscored", 0)
    n_entities = telemetry.get("n_entities", 0)
    n_edges_has_entity = telemetry.get("n_edges_has_entity", 0)
    n_edges_evolved_to = telemetry.get("n_edges_evolved_to", 0)
    
    # Node labels
    labels = [
        f"JSONL Source Files ({n_companies} Companies)",
        f"Company Nodes Loaded ({n_companies})",
        f"Filing Nodes Loaded ({n_filings})",
        f"Section Nodes Loaded ({n_sections})",
        f"FinBERT Scored Chunks ({n_chunks_scored})",
        f"UNSCORED Chunks ({n_chunks_unscored})",
        f"Chunk Nodes Loaded ({n_chunks_scored})",
        f"Entity Nodes Linked ({n_entities})",
        f"EVOLVED_TO Edges Linked ({n_edges_evolved_to})"
    ]
    
    # Node colors
    colors = [
        "#1f77b4",  # Source: blue
        "#ff7f0e",  # Company: orange
        "#2ca02c",  # Filing: green
        "#d62728",  # Section: red
        "#9467bd",  # Scored: purple
        "#e377c2",  # Unscored: pink
        "#8c564b",  # Chunk: brown
        "#bcbd22",  # Entity: lime
        "#17becf"   # Evolved: cyan
    ]
    
    # Source, Target, Value lists
    sources = []
    targets = []
    values = []
    
    # Flow 1: Source -> Company
    sources.append(0)
    targets.append(1)
    values.append(n_companies)
    
    # Flow 2: Company -> Filing
    sources.append(1)
    targets.append(2)
    values.append(n_filings)
    
    # Flow 3: Filing -> Section
    sources.append(2)
    targets.append(3)
    values.append(n_sections)
    
    # Flow 4: Section -> Scored Chunks
    sources.append(3)
    targets.append(4)
    values.append(n_chunks_scored)
    
    # Flow 5: Section -> Unscored Chunks
    sources.append(3)
    targets.append(5)
    values.append(n_chunks_unscored)
    
    # Flow 6: Scored Chunks -> Chunk Nodes
    sources.append(4)
    targets.append(6)
    values.append(n_chunks_scored)
    
    # Flow 7: Chunk Nodes -> Entity Nodes
    sources.append(6)
    targets.append(7)
    values.append(n_edges_has_entity)
    
    # Flow 8: Section Nodes -> EVOLVED_TO Edges
    sources.append(3)
    targets.append(8)
    values.append(n_edges_evolved_to)
    
    # Create the figure
    fig = go.Figure(data=[go.Sankey(
        node = dict(
          pad = 15,
          thickness = 20,
          line = dict(color = "black", width = 0.5),
          label = labels,
          color = colors
        ),
        link = dict(
          source = sources,
          target = targets,
          value = values,
          color = "rgba(128, 128, 128, 0.4)" # semi-transparent gray links
      ))])
      
    fig.update_layout(
        title_text="Project FinSight: Week 3 Ingestion & NLP Pipeline Flow Analysis",
        font_size=12,
        width=1200,
        height=800
    )
    
    # Ensure assets directory exists
    os.makedirs(os.path.dirname(OUTPUT_HTML), exist_ok=True)
    
    # Export interactive HTML
    fig.write_html(OUTPUT_HTML)
    logger.info(f"Successfully exported interactive HTML to {OUTPUT_HTML}")
    
    # Try exporting static PNG
    try:
        fig.write_image(OUTPUT_PNG)
        logger.info(f"Successfully exported static PNG image to {OUTPUT_PNG}")
    except Exception as e:
        logger.warning(f"Static image export skipped (requires kaleido): {e}")

if __name__ == "__main__":
    main()
