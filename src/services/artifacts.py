"""
Artifact storage for heatmaps and visualizations.
"""

import os
import uuid
from pathlib import Path
from typing import Optional

from ..config import settings
from ..utils import get_logger


logger = get_logger(__name__)


class ArtifactStore:
    """
    Interface for storing artifacts (heatmaps, visualizations).
    Currently file-based; designed to be swapped with S3/object storage.
    """
    
    def __init__(self, base_path: str = "./artifacts"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Artifact store initialized at {self.base_path.absolute()}")
    
    def save_artifact(self, data: bytes, extension: str = "png") -> str:
        """
        Save artifact and return its ID.
        
        Args:
            data: Binary data to save.
            extension: File extension.
            
        Returns:
            Artifact ID.
        """
        artifact_id = str(uuid.uuid4())
        filename = f"{artifact_id}.{extension}"
        filepath = self.base_path / filename
        
        with open(filepath, "wb") as f:
            f.write(data)
        
        logger.debug(f"Saved artifact {artifact_id} ({len(data)} bytes)")
        return artifact_id
    
    def get_artifact(self, artifact_id: str) -> Optional[bytes]:
        """
        Retrieve artifact by ID.
        
        Args:
            artifact_id: Artifact ID (without extension).
            
        Returns:
            Binary data or None if not found.
        """
        # Try common extensions
        for ext in ["png", "jpg", "jpeg"]:
            filepath = self.base_path / f"{artifact_id}.{ext}"
            if filepath.exists():
                with open(filepath, "rb") as f:
                    return f.read()
        
        logger.warning(f"Artifact {artifact_id} not found")
        return None
    
    def delete_artifact(self, artifact_id: str) -> bool:
        """Delete artifact by ID."""
        for ext in ["png", "jpg", "jpeg"]:
            filepath = self.base_path / f"{artifact_id}.{ext}"
            if filepath.exists():
                filepath.unlink()
                logger.debug(f"Deleted artifact {artifact_id}")
                return True
        return False
    
    def cleanup_old_artifacts(self, max_age_seconds: int = 3600):
        """Clean up old artifacts."""
        import time
        now = time.time()
        deleted = 0
        
        for filepath in self.base_path.glob("*"):
            if filepath.is_file():
                age = now - filepath.stat().st_mtime
                if age > max_age_seconds:
                    filepath.unlink()
                    deleted += 1
        
        if deleted:
            logger.info(f"Cleaned up {deleted} old artifacts")


# Global store instance
_artifact_store: Optional[ArtifactStore] = None


def get_artifact_store() -> ArtifactStore:
    """Get or create the global artifact store."""
    global _artifact_store
    if _artifact_store is None:
        artifacts_path = os.getenv("ARTIFACTS_PATH", "./artifacts")
        _artifact_store = ArtifactStore(artifacts_path)
    return _artifact_store
