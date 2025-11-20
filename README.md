# Semantic Normalization Framework

> **Note**: This is an architectural design and implementation showcase. The code demonstrates production-grade patterns and ML system design thinking. It serves as a portfolio piece illustrating data engineering to ML engineering capabilities.

A declarative, Python-based normalization pipeline designed for hyper-focused domains. Uses dense vector embeddings to normalize messy text variations during batch jobs, without relying on Large Language Models (LLMs).

## Overview

This framework demonstrates advanced data engineering capabilities for ML operations:

- **Semantic Search**: Uses sentence-transformers for dense vector embeddings
- **Vector Database**: Leverages Milvus Lite for efficient similarity search
- **Human-in-the-Loop**: Clusters unmatched values using scikit-learn for continuous improvement
- **Declarative Configuration**: All parameters in YAML, no hardcoded values
- **Domain-Focused**: Designed for hyper-focused use cases with curated corpus

## Design Philosophy

### Why Not LLMs?
- **Cost**: No API calls, runs entirely locally
- **Speed**: Embeddings are 100x faster than LLM inference
- **Determinism**: Same input always produces same output
- **No Hallucinations**: Returns actual corpus matches, not generated text

### Why Vector Embeddings?
- **Semantic Understanding**: "MBP" and "MacBook Pro" are mathematically similar
- **Fuzzy Matching**: Handles typos, abbreviations, and variations automatically
- **Scalable**: Sub-millisecond search even with thousands of corpus entries

### Why Human-in-the-Loop?
- **Continuous Improvement**: Unmatched values reveal gaps in corpus
- **Domain Expertise**: Clustering helps experts identify patterns
- **Data Quality**: Ensures precision over recall in critical domains

### Why Batch-Oriented?
- **Efficiency**: Process millions of records in single job
- **Simplicity**: No infrastructure for real-time serving
- **Cost-Effective**: Run during off-peak hours on scheduled jobs

## Architecture

```
┌─────────────────┐
│  Corpus (MD)    │  ← Domain knowledge in markdown files
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Sentence        │  ← Generate embeddings
│ Transformers    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Milvus Lite    │  ← Vector similarity search
│  (Vector DB)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  normalize_     │  ← Main API function
│  values()       │
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
  Match   No Match
    │         │
    │         ▼
    │   ┌──────────┐
    │   │ sklearn  │  ← Cluster for review
    │   │ DBSCAN   │
    │   └──────────┘
    │         │
    ▼         ▼
┌─────────────────┐
│     Output      │  ← Normalized data + cluster report
└─────────────────┘
```

## Project Structure

```
semantic-normalization-framework/
├── config/
│   └── config.yaml              # Declarative configuration
├── corpus/
│   ├── _template.md             # Template for new corpus files
│   ├── product_names.md         # Example: Product normalization
│   ├── order_status.md          # Example: Status normalization
│   └── locations.md             # Example: Geographic normalization
├── src/
│   ├── __init__.py              # Package exports
│   ├── embeddings.py            # Sentence-transformers wrapper
│   ├── vector_store.py          # Milvus Lite operations
│   ├── corpus_loader.py         # Parse markdown corpus files
│   ├── normalizer.py            # Core normalization engine
│   ├── clustering.py            # Sklearn clustering for unmatched
│   └── main.py                  # Pipeline orchestration
├── output/                      # Generated outputs (created at runtime)
├── data/                        # Vector DB storage (created at runtime)
├── logs/                        # Application logs (created at runtime)
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Quick Start

### Installation

```bash
# Clone or download the repository
cd semantic-normalization-framework

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
import pandas as pd
from src import run_pipeline

# Your messy data
data = pd.DataFrame({
    'product': ['MBP', 'macbook pro', 'iphone 15', 'airpods pro']
})

# Run normalization pipeline
result = run_pipeline(
    input_data=data,
    column_to_normalize='product',
    config_path='config/config.yaml',
    similarity_threshold=0.85
)

print(result)
```

### Output Columns

The pipeline adds three columns to your DataFrame:

- `{column}_normalized`: The matched standard term (or None)
- `{column}_similarity`: Cosine similarity score (0.0 to 1.0)
- `{column}_matched`: Boolean indicating successful match

## Configuration

All parameters are controlled via `config/config.yaml`:

```yaml
model:
  name: "sentence-transformers/all-MiniLM-L6-v2"
  device: "cpu"

normalization:
  similarity_threshold: 0.85  # Match confidence threshold
  top_k: 5                    # Candidates to retrieve

clustering:
  algorithm: "DBSCAN"         # DBSCAN, KMeans, or AgglomerativeClustering
  eps: 0.15                   # Distance threshold
  min_samples: 2              # Minimum cluster size
```

## Creating Corpus Files

Corpus files define your domain knowledge. Use the template at `corpus/_template.md`:

```markdown
## Standard Term: MacBook Pro

### Description
Apple's professional laptop line.

### Variations
- macbook pro
- MBP
- Mac Book Pro
- macbookpro
- Apple MacBook Pro

### Context
This is a product category. Use this standardized name for all references.
```

**Key Points:**
- Use `## Standard Term: [CANONICAL_VALUE]` for each term
- List all variations under `### Variations` as bullet points
- Add domain context to improve understanding
- Multiple terms can exist in one file
- Files starting with `_` are ignored (like `_template.md`)

## Workflow

### 1. Initial Setup
```python
# Create your corpus files in corpus/
# Configure parameters in config/config.yaml
```

### 2. Run Normalization
```python
from src import run_pipeline

result_df = run_pipeline(
    input_data=your_dataframe,
    column_to_normalize='your_column',
    similarity_threshold=0.85
)
```

### 3. Review Unmatched Values
```bash
# Check clustering results
cat output/cluster_report.json

# Review unmatched values
cat output/unmatched_values.csv
```

### 4. Enhance Corpus
- Add newly identified variations to corpus files
- Run pipeline again with improved corpus
- Iterate until match rate is satisfactory

## Key Technical Concepts

### Vector Embeddings
- Uses `sentence-transformers` to convert text to 384-dimensional vectors
- Captures semantic meaning, not just exact string matches
- "MBP" and "MacBook Pro" have high similarity

### Semantic Search
- Milvus Lite provides fast cosine similarity search
- Returns top K most similar corpus entries
- Much faster than comparing every value to every corpus entry

### Human-in-the-Loop
- Unmatched values are clustered using DBSCAN
- Identifies patterns in data not yet in corpus
- Generates suggestions for corpus enhancement
- Continuous improvement cycle

## Technical Tradeoffs

### Strengths
- **High Precision**: Only matches above similarity threshold
- **Explainable**: Can inspect matched variations and similarity scores
- **Maintainable**: Corpus changes don't require retraining models
- **Lightweight**: Runs on CPU, no GPU required

### Limitations
- **Corpus-Dependent**: Quality limited by corpus completeness
- **Domain-Specific**: Not suitable for general-purpose NLP
- **Cold Start**: New domains require initial corpus curation
- **Scale**: Optimized for <10K corpus entries (batch use case)

### When to Use This Pattern
- Standardizing product names, locations, or status codes
- High-value domains where precision matters
- When you need audit trails and explainability
- Teams that can maintain domain-specific corpus files

### When NOT to Use
- Real-time APIs with <50ms latency requirements
- Domains with constantly changing vocabulary
- When you need generative capabilities
- Tasks requiring complex reasoning or context

## Example Use Cases

### Product Name Normalization
```python
# Input: ["MBP", "macbook pro", "MacBook Pro 14"]
# Output: ["MacBook Pro", "MacBook Pro", "MacBook Pro"]
```

### Order Status Normalization
```python
# Input: ["shipped", "in transit", "out for delivery"]
# Output: ["In Transit", "In Transit", "In Transit"]
```

### Location Normalization
```python
# Input: ["NYC", "New York City", "The Big Apple"]
# Output: ["New York City", "New York City", "New York City"]
```

## Advanced Usage

### Direct API Usage

```python
from src import build_index, normalize_dataframe
import pandas as pd

# Load config
config = yaml.safe_load(open('config/config.yaml'))

# Build index once
embedding_generator, vector_store = build_index(config)

# Normalize multiple datasets
df1 = normalize_dataframe(data1, 'column1', config, embedding_generator, vector_store)
df2 = normalize_dataframe(data2, 'column2', config, embedding_generator, vector_store)
```

### Custom Similarity Threshold

```python
# More strict matching (fewer matches, higher precision)
result = run_pipeline(data, 'column', similarity_threshold=0.95)

# More lenient matching (more matches, lower precision)
result = run_pipeline(data, 'column', similarity_threshold=0.75)
```

### Clustering Configuration

```yaml
clustering:
  algorithm: "DBSCAN"
  eps: 0.15          # Smaller = tighter clusters
  min_samples: 3     # Larger = fewer, larger clusters
```

## Performance Considerations

- **Corpus Size**: Framework scales well up to ~10K corpus entries
- **Batch Processing**: Designed for batch jobs, not real-time inference
- **Memory**: Model requires ~100MB, vector DB scales with corpus size
- **Speed**: Can normalize ~1000 values/second on CPU

## Portfolio Highlights

This framework demonstrates ML engineering thinking:

- **ML Engineering**: Embeddings, vector databases, semantic search over LLMs
- **Data Engineering**: ETL pipelines, batch processing, data quality loops
- **Software Engineering**: Modular design, dependency injection, externalized config
- **MLOps**: Human-in-the-loop feedback, continuous corpus improvement
- **System Design**: Understanding when NOT to use complex solutions

### Key Architectural Decisions
1. **Embeddings over LLMs**: Cost, speed, and determinism for normalization tasks
2. **Vector DB over exact matching**: Semantic similarity handles real-world messiness
3. **YAML config over hardcoded values**: Infrastructure-as-code mindset
4. **Markdown corpus over database**: Git-friendly, human-reviewable knowledge base
5. **Clustering for unmatched**: Data-driven corpus enhancement, not guesswork

## Dependencies

- `sentence-transformers`: Dense vector embeddings
- `pymilvus`: Vector database for similarity search
- `scikit-learn`: Clustering algorithms
- `pandas`: Data manipulation
- `pyyaml`: Configuration management

## Output Files

After running the pipeline:

```
output/
├── normalized_data.csv       # Full dataset with normalized columns
├── unmatched_values.csv      # Values that didn't match corpus
└── cluster_report.json       # Clustered unmatched values with suggestions
```

## Next Steps

1. **Customize Corpus**: Add your domain-specific terms
2. **Tune Parameters**: Adjust similarity threshold and clustering
3. **Monitor Performance**: Review match rates and cluster quality
4. **Iterate**: Continuously enhance corpus based on unmatched values

## License

This is a portfolio/demonstration project. Use as you see fit.

---

**Built to showcase ML Engineering readiness**
