"""
Semantic Normalization Framework

A declarative, Python-based normalization pipeline for hyper-focused domains.
Uses dense vector embeddings for semantic search without LLMs.
"""

__version__ = "0.1.0"

from .embeddings import EmbeddingGenerator, create_embedding_generator
from .vector_store import VectorStore, create_vector_store
from .corpus_loader import CorpusLoader, CorpusEntry, create_corpus_loader
from .normalizer import Normalizer, NormalizationResult, create_normalizer
from .clustering import UnmatchedClusterer, create_clusterer
from .main import run_pipeline, build_index, normalize_dataframe

__all__ = [
    # Main API
    'run_pipeline',
    'build_index',
    'normalize_dataframe',
    
    # Core Classes
    'EmbeddingGenerator',
    'VectorStore',
    'CorpusLoader',
    'Normalizer',
    'UnmatchedClusterer',
    
    # Data Classes
    'CorpusEntry',
    'NormalizationResult',
    
    # Factory Functions
    'create_embedding_generator',
    'create_vector_store',
    'create_corpus_loader',
    'create_normalizer',
    'create_clusterer',
]
