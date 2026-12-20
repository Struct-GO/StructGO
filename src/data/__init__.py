"""data sub-package — dataset loading and GO annotation utilities."""
from .annotations import GOAnnotationParser, GOTermAnalyzer
from .multi_chain_parser import MultiChainAnnotationParser
from .multi_chain_dataset import (
    ESM2EmbeddingLoader,
    ProteinGODatasetV11,
    custom_collate_v11,
    get_dataloaders_v11,
)
from .go_hierarchy import (
    GOHierarchy,
    HierarchicalConsistencyLoss,
    AncestorPropagator,
    download_obo,
)

__all__ = [
    "GOAnnotationParser",
    "GOTermAnalyzer",
    "MultiChainAnnotationParser",
    "ESM2EmbeddingLoader",
    "ProteinGODatasetV11",
    "custom_collate_v11",
    "get_dataloaders_v11",
    "GOHierarchy",
    "HierarchicalConsistencyLoss",
    "AncestorPropagator",
    "download_obo",
]
