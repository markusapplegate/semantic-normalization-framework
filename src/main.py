"""
Main Pipeline

Orchestrates the complete semantic normalization workflow:
1. Load configuration
2. Load and index corpus
3. Normalize data
4. Cluster unmatched values
5. Generate reports for human review
"""

import logging
import json
from pathlib import Path
from typing import Optional
import pandas as pd
import yaml

from .corpus_loader import create_corpus_loader
from .embeddings import create_embedding_generator
from .vector_store import create_vector_store
from .normalizer import create_normalizer
from .clustering import create_clusterer


def setup_logging(config: dict):
    """
    Configure logging based on configuration.
    
    Args:
        config: Dictionary containing 'logging' configuration section
    """
    log_config = config.get("logging", {})
    log_level = log_config.get("level", "INFO")
    log_file = log_config.get("log_file", None)
    console_output = log_config.get("console_output", True)
    
    # Configure logging
    handlers = []
    
    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )
        handlers.append(console_handler)
    
    if log_file:
        # Create log directory if needed
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )
        handlers.append(file_handler)
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        handlers=handlers,
        force=True
    )


def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def build_index(config: dict) -> tuple:
    """
    Build the vector index from corpus files.
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Tuple of (embedding_generator, vector_store)
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Building Vector Index from Corpus")
    logger.info("=" * 60)
    
    # Initialize components
    corpus_loader = create_corpus_loader(config)
    embedding_generator = create_embedding_generator(config)
    
    # Load corpus entries
    corpus_entries = corpus_loader.load_all()
    logger.info(f"Loaded {len(corpus_entries)} corpus entries")
    
    # Prepare data for embedding
    texts, metadata = corpus_loader.build_embedding_data(corpus_entries)
    logger.info(f"Prepared {len(texts)} texts for embedding")
    
    # Generate embeddings
    logger.info("Generating embeddings...")
    embeddings = embedding_generator.encode_batch(
        texts,
        batch_size=config.get("normalization", {}).get("batch_size", 32)
    )
    logger.info(f"Generated embeddings with shape: {embeddings.shape}")
    
    # Create and populate vector store
    embedding_dim = embedding_generator.get_embedding_dimension()
    vector_store = create_vector_store(config, embedding_dim)
    
    logger.info("Inserting vectors into Milvus...")
    vector_store.insert(embeddings, metadata)
    
    # Display stats
    stats = vector_store.get_stats()
    logger.info(f"Index built successfully: {stats}")
    
    return embedding_generator, vector_store


def normalize_dataframe(
    df: pd.DataFrame,
    column: str,
    config: dict,
    embedding_generator,
    vector_store,
    similarity_threshold: Optional[float] = None
) -> pd.DataFrame:
    """
    Normalize a DataFrame column.
    
    Args:
        df: Input DataFrame
        column: Column to normalize
        config: Configuration dictionary
        embedding_generator: Initialized EmbeddingGenerator
        vector_store: Initialized VectorStore with corpus
        similarity_threshold: Optional similarity threshold override
    
    Returns:
        DataFrame with normalized columns added
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info(f"Normalizing Column: {column}")
    logger.info("=" * 60)
    
    # Create normalizer
    normalizer = create_normalizer(config, embedding_generator, vector_store)
    
    # Normalize
    df_normalized = normalizer.normalize_values(df, column, similarity_threshold)
    
    return df_normalized


def cluster_and_report(
    df_normalized: pd.DataFrame,
    column: str,
    config: dict,
    embedding_generator
) -> dict:
    """
    Cluster unmatched values and generate reports.
    
    Args:
        df_normalized: Normalized DataFrame
        column: Original column name
        config: Configuration dictionary
        embedding_generator: Initialized EmbeddingGenerator
    
    Returns:
        Dictionary with cluster results and suggestions
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Clustering Unmatched Values")
    logger.info("=" * 60)
    
    # Get unmatched values
    matched_col = f'{column}_matched'
    unmatched_df = df_normalized[~df_normalized[matched_col]]
    
    if unmatched_df.empty:
        logger.info("No unmatched values found. Skipping clustering.")
        return {
            'clusters': {},
            'report': pd.DataFrame(),
            'suggestions': []
        }
    
    # Get unique unmatched values
    unmatched_values = unmatched_df[column].dropna().unique().tolist()
    logger.info(f"Found {len(unmatched_values)} unique unmatched values")
    
    # Create clusterer and cluster
    clusterer = create_clusterer(config, embedding_generator)
    clusters = clusterer.cluster_unmatched(unmatched_values)
    
    # Generate reports
    cluster_report = clusterer.generate_cluster_report(clusters)
    suggestions = clusterer.suggest_corpus_additions(clusters)
    
    logger.info(f"Generated {len(suggestions)} suggestions for corpus enhancement")
    
    return {
        'clusters': clusters,
        'report': cluster_report,
        'suggestions': suggestions
    }


def save_outputs(
    df_normalized: pd.DataFrame,
    cluster_results: dict,
    config: dict,
    column: str
):
    """
    Save all outputs to configured paths.
    
    Args:
        df_normalized: Normalized DataFrame
        cluster_results: Clustering results
        config: Configuration dictionary
        column: Original column name
    """
    logger = logging.getLogger(__name__)
    output_config = config.get("output", {})
    
    # Create output directory
    for path_key in ['unmatched_log_path', 'cluster_report_path', 'normalized_data_path']:
        path = output_config.get(path_key, '')
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save normalized data
    normalized_path = output_config.get("normalized_data_path", "./output/normalized_data.csv")
    df_normalized.to_csv(normalized_path, index=False)
    logger.info(f"Saved normalized data to: {normalized_path}")
    
    # Save unmatched values
    unmatched_path = output_config.get("unmatched_log_path", "./output/unmatched_values.csv")
    matched_col = f'{column}_matched'
    unmatched_df = df_normalized[~df_normalized[matched_col]]
    unmatched_df.to_csv(unmatched_path, index=False)
    logger.info(f"Saved unmatched values to: {unmatched_path}")
    
    # Save cluster report
    if not cluster_results['report'].empty:
        report_path = output_config.get("cluster_report_path", "./output/cluster_report.json")
        
        # Convert report to JSON-serializable format
        report_data = {
            'clusters': {
                str(k): v for k, v in cluster_results['clusters'].items()
            },
            'suggestions': cluster_results['suggestions']
        }
        
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        logger.info(f"Saved cluster report to: {report_path}")


def run_pipeline(
    input_data: pd.DataFrame,
    column_to_normalize: str,
    config_path: str = "config/config.yaml",
    similarity_threshold: Optional[float] = None
) -> pd.DataFrame:
    """
    Run the complete normalization pipeline.
    
    This is the main entry point for using the framework.
    
    Args:
        input_data: DataFrame with data to normalize
        column_to_normalize: Name of the column to normalize
        config_path: Path to configuration file
        similarity_threshold: Optional similarity threshold override
    
    Returns:
        DataFrame with normalized values and additional columns
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    setup_logging(config)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("Semantic Normalization Pipeline Started")
    logger.info("=" * 60)
    
    # Step 1: Build index
    embedding_generator, vector_store = build_index(config)
    
    # Step 2: Normalize data
    df_normalized = normalize_dataframe(
        input_data,
        column_to_normalize,
        config,
        embedding_generator,
        vector_store,
        similarity_threshold
    )
    
    # Step 3: Cluster unmatched values
    cluster_results = cluster_and_report(
        df_normalized,
        column_to_normalize,
        config,
        embedding_generator
    )
    
    # Step 4: Save outputs
    save_outputs(df_normalized, cluster_results, config, column_to_normalize)
    
    logger.info("=" * 60)
    logger.info("Pipeline Completed Successfully")
    logger.info("=" * 60)
    
    return df_normalized


if __name__ == "__main__":
    """
    Example usage of the normalization pipeline.
    """
    # Create sample data
    sample_data = pd.DataFrame({
        'product': [
            'MBP',
            'macbook pro',
            'MacBook Pro',
            'iphone 15',
            'iPhone15',
            'airpods pro',
            'AirPods Pro',
            'iPad Mini',  # Not in corpus (will be unmatched)
            'Apple Watch'  # Not in corpus (will be unmatched)
        ]
    })
    
    # Run pipeline
    result_df = run_pipeline(
        input_data=sample_data,
        column_to_normalize='product',
        config_path='config/config.yaml',
        similarity_threshold=0.85
    )
    
    print("\nNormalization Results:")
    print(result_df)
