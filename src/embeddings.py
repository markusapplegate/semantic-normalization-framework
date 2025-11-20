"""
Embeddings Module

Handles generation of dense vector embeddings using sentence-transformers.
Loads the model from configuration and provides methods for encoding text to vectors.
"""

import logging
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Wrapper for sentence-transformers model to generate embeddings.
    
    Attributes:
        model_name: Name of the sentence-transformers model
        device: Device to run the model on ('cpu', 'cuda', 'mps')
        model: Loaded SentenceTransformer model instance
    """
    
    def __init__(self, model_name: str, device: str = "cpu"):
        """
        Initialize the embedding generator with specified model and device.
        
        Args:
            model_name: Hugging Face model identifier
            device: Computing device ('cpu', 'cuda', 'mps')
        """
        self.model_name = model_name
        self.device = device
        logger.info(f"Loading embedding model: {model_name} on device: {device}")
        self.model = SentenceTransformer(model_name, device=device)
        logger.info(f"Model loaded successfully. Embedding dimension: {self.get_embedding_dimension()}")
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for input text(s).
        
        Args:
            texts: Single string or list of strings to encode
            batch_size: Batch size for encoding
            show_progress_bar: Whether to display progress during encoding
            normalize: Whether to normalize embeddings to unit length
        
        Returns:
            numpy array of embeddings (shape: [n_texts, embedding_dim])
        """
        if isinstance(texts, str):
            texts = [texts]
        
        logger.debug(f"Encoding {len(texts)} texts with batch_size={batch_size}")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimensionality of the embedding vectors.
        
        Returns:
            Integer dimension of embeddings
        """
        return self.model.get_sentence_embedding_dimension()
    
    def encode_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Convenience method for batch encoding with progress tracking.
        
        Args:
            texts: List of strings to encode
            batch_size: Batch size for encoding
        
        Returns:
            numpy array of embeddings
        """
        logger.info(f"Batch encoding {len(texts)} texts")
        return self.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize=True
        )


def create_embedding_generator(config: dict) -> EmbeddingGenerator:
    """
    Factory function to create an EmbeddingGenerator from configuration.
    
    Args:
        config: Dictionary containing 'model' configuration section
    
    Returns:
        Initialized EmbeddingGenerator instance
    """
    model_config = config.get("model", {})
    model_name = model_config.get("name", "sentence-transformers/all-MiniLM-L6-v2")
    device = model_config.get("device", "cpu")
    
    return EmbeddingGenerator(model_name=model_name, device=device)
