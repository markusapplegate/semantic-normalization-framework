"""
Vector Store Module

Manages Milvus Lite vector database for semantic search operations.
Handles collection creation, embedding insertion, and similarity search.
"""

import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
from pymilvus import MilvusClient, DataType


logger = logging.getLogger(__name__)


class VectorStore:
    """
    Wrapper for Milvus Lite vector database operations.
    
    Attributes:
        db_path: Path to the Milvus Lite database file
        collection_name: Name of the collection storing embeddings
        embedding_dim: Dimension of embedding vectors
        metric_type: Distance metric ('COSINE', 'L2', 'IP')
        client: MilvusClient instance
    """
    
    def __init__(
        self,
        db_path: str,
        collection_name: str,
        embedding_dim: int,
        metric_type: str = "COSINE"
    ):
        """
        Initialize vector store with Milvus Lite.
        
        Args:
            db_path: File path for Milvus Lite database
            collection_name: Name for the vector collection
            embedding_dim: Dimensionality of embeddings
            metric_type: Distance metric for similarity search
        """
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.metric_type = metric_type
        
        logger.info(f"Initializing Milvus Lite at {db_path}")
        self.client = MilvusClient(db_path)
        
        # Create collection if it doesn't exist
        self._create_collection()
    
    def _create_collection(self):
        """
        Create a Milvus collection with appropriate schema.
        If collection exists, it will be dropped and recreated.
        """
        # Drop existing collection to start fresh
        if self.client.has_collection(self.collection_name):
            logger.info(f"Dropping existing collection: {self.collection_name}")
            self.client.drop_collection(self.collection_name)
        
        logger.info(f"Creating collection: {self.collection_name}")
        
        # Create collection with auto-ID
        self.client.create_collection(
            collection_name=self.collection_name,
            dimension=self.embedding_dim,
            metric_type=self.metric_type,
            auto_id=True
        )
        
        logger.info(f"Collection created successfully with dimension={self.embedding_dim}")
    
    def insert(
        self,
        embeddings: np.ndarray,
        metadata: List[Dict]
    ) -> List[int]:
        """
        Insert embeddings with associated metadata into the collection.
        
        Args:
            embeddings: Array of embedding vectors (shape: [n, embedding_dim])
            metadata: List of dictionaries containing metadata for each embedding
                     Should include 'standard_term', 'variation', etc.
        
        Returns:
            List of IDs for inserted records
        """
        if len(embeddings) != len(metadata):
            raise ValueError(f"Embeddings count {len(embeddings)} doesn't match metadata count {len(metadata)}")
        
        logger.info(f"Inserting {len(embeddings)} vectors into collection")
        
        # Prepare data for insertion
        data = []
        for i, (embedding, meta) in enumerate(zip(embeddings, metadata)):
            record = {
                "vector": embedding.tolist(),
                **meta  # Unpack metadata fields
            }
            data.append(record)
        
        # Insert into collection
        result = self.client.insert(
            collection_name=self.collection_name,
            data=data
        )
        
        logger.info(f"Inserted {result['insert_count']} vectors successfully")
        return result.get('ids', [])
    
    def search(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 5,
        output_fields: Optional[List[str]] = None
    ) -> List[List[Dict]]:
        """
        Search for similar vectors in the collection.
        
        Args:
            query_embeddings: Query vectors (shape: [n_queries, embedding_dim])
            top_k: Number of top results to return per query
            output_fields: List of metadata fields to return
        
        Returns:
            List of results for each query, each result is a list of dicts with:
            - 'id': Vector ID
            - 'distance': Similarity score
            - Additional metadata fields if requested
        """
        if query_embeddings.ndim == 1:
            query_embeddings = query_embeddings.reshape(1, -1)
        
        logger.debug(f"Searching {len(query_embeddings)} queries with top_k={top_k}")
        
        if output_fields is None:
            output_fields = ["standard_term", "variation", "context"]
        
        results = self.client.search(
            collection_name=self.collection_name,
            data=query_embeddings.tolist(),
            limit=top_k,
            output_fields=output_fields
        )
        
        return results
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the collection.
        
        Returns:
            Dictionary with collection statistics
        """
        stats = self.client.get_collection_stats(self.collection_name)
        return {
            "collection_name": self.collection_name,
            "row_count": stats.get("row_count", 0),
            "embedding_dim": self.embedding_dim,
            "metric_type": self.metric_type
        }
    
    def clear(self):
        """
        Clear all data from the collection.
        """
        logger.warning(f"Clearing all data from collection: {self.collection_name}")
        self.client.drop_collection(self.collection_name)
        self._create_collection()


def create_vector_store(config: dict, embedding_dim: int) -> VectorStore:
    """
    Factory function to create a VectorStore from configuration.
    
    Args:
        config: Dictionary containing 'vector_db' configuration section
        embedding_dim: Dimension of embeddings (from model)
    
    Returns:
        Initialized VectorStore instance
    """
    vector_db_config = config.get("vector_db", {})
    db_path = vector_db_config.get("db_path", "./data/milvus_lite.db")
    collection_name = vector_db_config.get("collection_name", "normalization_corpus")
    metric_type = vector_db_config.get("metric_type", "COSINE")
    
    return VectorStore(
        db_path=db_path,
        collection_name=collection_name,
        embedding_dim=embedding_dim,
        metric_type=metric_type
    )
