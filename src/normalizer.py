"""
Normalizer Module

Core normalization engine that uses semantic search to normalize messy data.
Provides the main normalize_values() function for DataFrame columns.
"""

import logging
from typing import List, Dict, Optional, Tuple
import pandas as pd
import numpy as np
from dataclasses import dataclass

from .embeddings import EmbeddingGenerator
from .vector_store import VectorStore


logger = logging.getLogger(__name__)


@dataclass
class NormalizationResult:
    """
    Result of normalizing a single value.
    
    Attributes:
        original_value: The input value
        normalized_value: The matched standard term (or None if no match)
        similarity_score: Cosine similarity score of the match
        matched: Whether a match was found above threshold
        candidates: List of top candidate matches
    """
    original_value: str
    normalized_value: Optional[str]
    similarity_score: float
    matched: bool
    candidates: List[Dict]


class Normalizer:
    """
    Semantic normalization engine using vector similarity search.
    """
    
    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        vector_store: VectorStore,
        similarity_threshold: float = 0.85,
        top_k: int = 5
    ):
        """
        Initialize the normalizer.
        
        Args:
            embedding_generator: EmbeddingGenerator instance
            vector_store: VectorStore instance with loaded corpus
            similarity_threshold: Minimum similarity for a match (0.0 to 1.0)
            top_k: Number of candidates to retrieve
        """
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        
        logger.info(f"Initialized Normalizer with threshold={similarity_threshold}, top_k={top_k}")
    
    def normalize_value(self, value: str) -> NormalizationResult:
        """
        Normalize a single value using semantic search.
        
        Args:
            value: The text value to normalize
        
        Returns:
            NormalizationResult object
        """
        # Handle empty or null values
        if not value or pd.isna(value):
            return NormalizationResult(
                original_value=value,
                normalized_value=None,
                similarity_score=0.0,
                matched=False,
                candidates=[]
            )
        
        # Generate embedding for the input value
        embedding = self.embedding_generator.encode(value)
        
        # Search vector store
        results = self.vector_store.search(
            query_embeddings=embedding,
            top_k=self.top_k,
            output_fields=["standard_term", "variation", "context"]
        )
        
        # Process results (results[0] since we only searched one value)
        candidates = []
        for hit in results[0]:
            # Convert distance to similarity score
            # For COSINE metric in Milvus, distance is already cosine similarity
            similarity = hit.get('distance', 0.0)
            
            candidates.append({
                'standard_term': hit['entity'].get('standard_term'),
                'variation': hit['entity'].get('variation'),
                'similarity': similarity
            })
        
        # Check if top match exceeds threshold
        if candidates and candidates[0]['similarity'] >= self.similarity_threshold:
            normalized_value = candidates[0]['standard_term']
            similarity_score = candidates[0]['similarity']
            matched = True
        else:
            normalized_value = None
            similarity_score = candidates[0]['similarity'] if candidates else 0.0
            matched = False
        
        return NormalizationResult(
            original_value=value,
            normalized_value=normalized_value,
            similarity_score=similarity_score,
            matched=matched,
            candidates=candidates
        )
    
    def normalize_values(
        self,
        df: pd.DataFrame,
        col: str,
        similarity: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Normalize a column in a DataFrame using semantic search.
        
        This is the main API function as specified in the requirements.
        
        Args:
            df: Input DataFrame
            col: Column name to normalize
            similarity: Optional similarity threshold override
        
        Returns:
            DataFrame with additional columns:
            - {col}_normalized: The normalized values
            - {col}_similarity: Similarity scores
            - {col}_matched: Boolean indicating if matched
        """
        # Use provided similarity or default
        threshold = similarity if similarity is not None else self.similarity_threshold
        
        logger.info(f"Normalizing column '{col}' with threshold={threshold}")
        
        # Store original threshold and restore after
        original_threshold = self.similarity_threshold
        self.similarity_threshold = threshold
        
        # Get unique values to normalize (avoid redundant work)
        unique_values = df[col].dropna().unique()
        logger.info(f"Found {len(unique_values)} unique values to normalize")
        
        # Normalize each unique value
        normalization_map = {}
        for value in unique_values:
            result = self.normalize_value(value)
            normalization_map[value] = result
        
        # Apply normalization to DataFrame
        df_result = df.copy()
        
        df_result[f'{col}_normalized'] = df[col].map(
            lambda x: normalization_map.get(x).normalized_value if x in normalization_map else None
        )
        
        df_result[f'{col}_similarity'] = df[col].map(
            lambda x: normalization_map.get(x).similarity_score if x in normalization_map else 0.0
        )
        
        df_result[f'{col}_matched'] = df[col].map(
            lambda x: normalization_map.get(x).matched if x in normalization_map else False
        )
        
        # Restore original threshold
        self.similarity_threshold = original_threshold
        
        # Log statistics
        matched_count = df_result[f'{col}_matched'].sum()
        total_count = len(df_result)
        match_rate = (matched_count / total_count * 100) if total_count > 0 else 0
        
        logger.info(f"Normalization complete: {matched_count}/{total_count} ({match_rate:.1f}%) matched")
        
        return df_result
    
    def get_unmatched_values(
        self,
        df: pd.DataFrame,
        col: str
    ) -> pd.DataFrame:
        """
        Extract unmatched values from a normalized DataFrame.
        
        Args:
            df: DataFrame that has been normalized (contains {col}_matched column)
            col: Original column name
        
        Returns:
            DataFrame containing only unmatched values with their details
        """
        matched_col = f'{col}_matched'
        
        if matched_col not in df.columns:
            raise ValueError(f"DataFrame does not appear to be normalized. Missing column: {matched_col}")
        
        # Filter to unmatched rows
        unmatched_df = df[~df[matched_col]].copy()
        
        # Select relevant columns
        relevant_cols = [col, f'{col}_normalized', f'{col}_similarity', matched_col]
        unmatched_df = unmatched_df[relevant_cols]
        
        logger.info(f"Extracted {len(unmatched_df)} unmatched values")
        
        return unmatched_df


def create_normalizer(
    config: dict,
    embedding_generator: EmbeddingGenerator,
    vector_store: VectorStore
) -> Normalizer:
    """
    Factory function to create a Normalizer from configuration.
    
    Args:
        config: Dictionary containing 'normalization' configuration section
        embedding_generator: Initialized EmbeddingGenerator
        vector_store: Initialized VectorStore with corpus data
    
    Returns:
        Initialized Normalizer instance
    """
    norm_config = config.get("normalization", {})
    similarity_threshold = norm_config.get("similarity_threshold", 0.85)
    top_k = norm_config.get("top_k", 5)
    
    return Normalizer(
        embedding_generator=embedding_generator,
        vector_store=vector_store,
        similarity_threshold=similarity_threshold,
        top_k=top_k
    )
