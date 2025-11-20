"""
Corpus Loader Module

Parses corpus markdown files to extract standard terms and their variations.
Builds the knowledge base for semantic normalization.
"""

import logging
import re
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass
class CorpusEntry:
    """
    Represents a single standard term and its variations from corpus.
    
    Attributes:
        standard_term: The canonical/normalized term
        variations: List of all variations that should map to this term
        description: Description of the standard term
        context: Additional context information
        source_file: Which corpus file this entry came from
    """
    standard_term: str
    variations: List[str]
    description: str = ""
    context: str = ""
    source_file: str = ""


class CorpusLoader:
    """
    Loads and parses corpus markdown files to extract normalization mappings.
    """
    
    def __init__(self, corpus_path: str, file_pattern: str = "*.md"):
        """
        Initialize corpus loader.
        
        Args:
            corpus_path: Directory containing corpus markdown files
            file_pattern: Glob pattern for corpus files (default: "*.md")
        """
        self.corpus_path = Path(corpus_path)
        self.file_pattern = file_pattern
        logger.info(f"Initialized CorpusLoader for path: {corpus_path}")
    
    def load_all(self) -> List[CorpusEntry]:
        """
        Load all corpus entries from all markdown files in the corpus directory.
        
        Returns:
            List of CorpusEntry objects
        """
        all_entries = []
        
        # Find all matching files
        corpus_files = list(self.corpus_path.glob(self.file_pattern))
        
        # Filter out template files
        corpus_files = [f for f in corpus_files if not f.name.startswith('_')]
        
        logger.info(f"Found {len(corpus_files)} corpus files to process")
        
        for file_path in corpus_files:
            logger.debug(f"Processing corpus file: {file_path.name}")
            entries = self._parse_file(file_path)
            all_entries.extend(entries)
            logger.debug(f"Extracted {len(entries)} entries from {file_path.name}")
        
        logger.info(f"Loaded {len(all_entries)} total corpus entries")
        return all_entries
    
    def _parse_file(self, file_path: Path) -> List[CorpusEntry]:
        """
        Parse a single markdown file to extract corpus entries.
        
        Args:
            file_path: Path to the markdown file
        
        Returns:
            List of CorpusEntry objects from this file
        """
        entries = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Split by standard term sections (## Standard Term:)
        sections = re.split(r'\n##\s+Standard Term:\s*', content)
        
        # Skip the first section (file header/preamble)
        for section in sections[1:]:
            entry = self._parse_section(section, file_path.name)
            if entry:
                entries.append(entry)
        
        return entries
    
    def _parse_section(self, section: str, source_file: str) -> CorpusEntry:
        """
        Parse a single standard term section.
        
        Args:
            section: Text content of the section
            source_file: Name of the source file
        
        Returns:
            CorpusEntry object or None if parsing fails
        """
        lines = section.strip().split('\n')
        
        if not lines:
            return None
        
        # First line is the standard term
        standard_term = lines[0].strip()
        
        # Initialize fields
        description = ""
        variations = []
        context = ""
        
        # Parse sections
        current_section = None
        
        for line in lines[1:]:
            line = line.strip()
            
            # Detect section headers
            if line.startswith('### Description'):
                current_section = 'description'
                continue
            elif line.startswith('### Variations'):
                current_section = 'variations'
                continue
            elif line.startswith('### Context'):
                current_section = 'context'
                continue
            elif line.startswith('### Examples'):
                current_section = 'examples'
                continue
            elif line.startswith('###'):
                current_section = None
                continue
            
            # Skip comments and empty lines
            if not line or line.startswith('<!--') or line.startswith('-->'):
                continue
            
            # Parse content based on current section
            if current_section == 'description' and line:
                description += line + " "
            elif current_section == 'variations' and line.startswith('-'):
                # Extract variation (remove leading "- ")
                variation = line[1:].strip()
                if variation:
                    variations.append(variation)
            elif current_section == 'context' and line:
                context += line + " "
        
        # Clean up whitespace
        description = description.strip()
        context = context.strip()
        
        if not standard_term:
            logger.warning(f"No standard term found in section from {source_file}")
            return None
        
        logger.debug(f"Parsed entry: {standard_term} with {len(variations)} variations")
        
        return CorpusEntry(
            standard_term=standard_term,
            variations=variations,
            description=description,
            context=context,
            source_file=source_file
        )
    
    def build_embedding_data(self, entries: List[CorpusEntry]) -> Tuple[List[str], List[Dict]]:
        """
        Prepare data for embedding generation from corpus entries.
        
        Args:
            entries: List of CorpusEntry objects
        
        Returns:
            Tuple of (texts_to_embed, metadata_list)
        """
        texts = []
        metadata = []
        
        for entry in entries:
            # Create embeddings for each variation
            for variation in entry.variations:
                texts.append(variation)
                metadata.append({
                    "standard_term": entry.standard_term,
                    "variation": variation,
                    "description": entry.description,
                    "context": entry.context,
                    "source_file": entry.source_file
                })
            
            # Also embed the standard term itself
            texts.append(entry.standard_term)
            metadata.append({
                "standard_term": entry.standard_term,
                "variation": entry.standard_term,
                "description": entry.description,
                "context": entry.context,
                "source_file": entry.source_file
            })
        
        logger.info(f"Prepared {len(texts)} texts for embedding from {len(entries)} corpus entries")
        return texts, metadata


def create_corpus_loader(config: dict) -> CorpusLoader:
    """
    Factory function to create a CorpusLoader from configuration.
    
    Args:
        config: Dictionary containing 'corpus' configuration section
    
    Returns:
        Initialized CorpusLoader instance
    """
    corpus_config = config.get("corpus", {})
    corpus_path = corpus_config.get("path", "./corpus")
    file_pattern = corpus_config.get("file_pattern", "*.md")
    
    return CorpusLoader(corpus_path=corpus_path, file_pattern=file_pattern)
