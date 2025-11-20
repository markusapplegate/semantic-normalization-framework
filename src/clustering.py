"""
Clustering Module

Uses scikit-learn to cluster unmatched values for human review.
Helps identify patterns in data that should be added to the corpus.
"""

import logging
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
from collections import defaultdict

from .embeddings import EmbeddingGenerator


logger = logging.getLogger(__name__)


class UnmatchedClusterer:
    """
    Clusters unmatched values to help identify patterns for corpus enhancement.
    """
    
    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        algorithm: str = "DBSCAN",
        eps: float = 0.15,
        min_samples: int = 2,
        n_clusters: int = 10,
        linkage: str = "average"
    ):
        """
        Initialize the clustering engine.
        
        Args:
            embedding_generator: EmbeddingGenerator instance
            algorithm: Clustering algorithm ('DBSCAN', 'KMeans', 'AgglomerativeClustering')
            eps: DBSCAN epsilon parameter
            min_samples: DBSCAN minimum samples
            n_clusters: Number of clusters for KMeans/Agglomerative
            linkage: Linkage method for AgglomerativeClustering
        """
        self.embedding_generator = embedding_generator
        self.algorithm = algorithm
        self.eps = eps
        self.min_samples = min_samples
        self.n_clusters = n_clusters
        self.linkage = linkage
        
        logger.info(f"Initialized UnmatchedClusterer with algorithm={algorithm}")
    
    def cluster_unmatched(
        self,
        unmatched_values: List[str]
    ) -> Dict[int, List[str]]:
        """
        Cluster a list of unmatched values.
        
        Args:
            unmatched_values: List of values that didn't match the corpus
        
        Returns:
            Dictionary mapping cluster_id to list of values in that cluster
        """
        if not unmatched_values:
            logger.warning("No unmatched values to cluster")
            return {}
        
        logger.info(f"Clustering {len(unmatched_values)} unmatched values")
        
        # Generate embeddings for unmatched values
        embeddings = self.embedding_generator.encode_batch(
            unmatched_values,
            batch_size=32
        )
        
        # Perform clustering based on selected algorithm
        if self.algorithm == "DBSCAN":
            clusterer = DBSCAN(
                eps=self.eps,
                min_samples=self.min_samples,
                metric='cosine'
            )
        elif self.algorithm == "KMeans":
            n_clusters = min(self.n_clusters, len(unmatched_values))
            clusterer = KMeans(
                n_clusters=n_clusters,
                random_state=42,
                n_init=10
            )
        elif self.algorithm == "AgglomerativeClustering":
            n_clusters = min(self.n_clusters, len(unmatched_values))
            clusterer = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage=self.linkage,
                metric='cosine'
            )
        else:
            raise ValueError(f"Unknown clustering algorithm: {self.algorithm}")
        
        # Fit and predict cluster labels
        cluster_labels = clusterer.fit_predict(embeddings)
        
        # Organize values by cluster
        clusters = defaultdict(list)
        for value, label in zip(unmatched_values, cluster_labels):
            clusters[int(label)].append(value)
        
        # Log cluster statistics
        n_clusters = len(clusters)
        noise_count = len(clusters.get(-1, []))  # DBSCAN noise points have label -1
        
        logger.info(f"Clustering complete: {n_clusters} clusters identified")
        if noise_count > 0:
            logger.info(f"DBSCAN noise points (cluster -1): {noise_count} values")
        
        return dict(clusters)
    
    def generate_cluster_report(
        self,
        clusters: Dict[int, List[str]]
    ) -> pd.DataFrame:
        """
        Generate a human-readable cluster report.
        
        Args:
            clusters: Dictionary mapping cluster_id to list of values
        
        Returns:
            DataFrame with cluster analysis
        """
        report_data = []
        
        for cluster_id, values in clusters.items():
            # Skip empty clusters
            if not values:
                continue
            
            # Calculate cluster statistics
            cluster_size = len(values)
            
            # Sort values for consistency
            sorted_values = sorted(values)
            
            report_data.append({
                'cluster_id': cluster_id,
                'cluster_size': cluster_size,
                'sample_values': ', '.join(sorted_values[:5]),  # First 5 values
                'all_values': sorted_values
            })
        
        df_report = pd.DataFrame(report_data)
        
        # Sort by cluster size descending
        if not df_report.empty:
            df_report = df_report.sort_values('cluster_size', ascending=False)
        
        logger.info(f"Generated cluster report with {len(df_report)} clusters")
        
        return df_report
    
    def suggest_corpus_additions(
        self,
        clusters: Dict[int, List[str]],
        min_cluster_size: int = 2
    ) -> List[Dict]:
        """
        Suggest potential corpus additions based on clusters.
        
        Args:
            clusters: Dictionary mapping cluster_id to list of values
            min_cluster_size: Minimum cluster size to suggest
        
        Returns:
            List of suggestions with cluster information
        """
        suggestions = []
        
        for cluster_id, values in clusters.items():
            # Skip small clusters and noise
            if cluster_id == -1 or len(values) < min_cluster_size:
                continue
            
            # Generate suggestion
            suggestion = {
                'cluster_id': cluster_id,
                'cluster_size': len(values),
                'suggested_standard_term': values[0],  # Most common or first value
                'variations': sorted(set(values)),
                'recommendation': (
                    f"Consider adding these {len(values)} similar values to corpus. "
                    f"Review and select appropriate standard term."
                )
            }
            
            suggestions.append(suggestion)
        
        # Sort by cluster size
        suggestions.sort(key=lambda x: x['cluster_size'], reverse=True)
        
        logger.info(f"Generated {len(suggestions)} corpus addition suggestions")
        
        return suggestions


def create_clusterer(
    config: dict,
    embedding_generator: EmbeddingGenerator
) -> UnmatchedClusterer:
    """
    Factory function to create an UnmatchedClusterer from configuration.
    
    Args:
        config: Dictionary containing 'clustering' configuration section
        embedding_generator: Initialized EmbeddingGenerator
    
    Returns:
        Initialized UnmatchedClusterer instance
    """
    cluster_config = config.get("clustering", {})
    algorithm = cluster_config.get("algorithm", "DBSCAN")
    eps = cluster_config.get("eps", 0.15)
    min_samples = cluster_config.get("min_samples", 2)
    n_clusters = cluster_config.get("n_clusters", 10)
    linkage = cluster_config.get("linkage", "average")
    
    return UnmatchedClusterer(
        embedding_generator=embedding_generator,
        algorithm=algorithm,
        eps=eps,
        min_samples=min_samples,
        n_clusters=n_clusters,
        linkage=linkage
    )
