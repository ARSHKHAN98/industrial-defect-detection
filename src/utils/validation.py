"""
Input validation utilities.
"""

from typing import Optional
from fastapi import UploadFile

from ..config import settings


class ImageValidationError(Exception):
    """Raised when image validation fails."""
    pass


async def validate_image_file(
    file: UploadFile,
    max_size_bytes: Optional[int] = None
) -> bytes:
    """
    Validate and read image file.
    
    Args:
        file: Uploaded file to validate.
        max_size_bytes: Maximum file size in bytes.
        
    Returns:
        File contents as bytes.
        
    Raises:
        ImageValidationError: If validation fails.
    """
    if max_size_bytes is None:
        max_size_bytes = settings.max_image_size_bytes
    
    # Check content type
    if not file.content_type or file.content_type not in settings.ALLOWED_FORMATS:
        raise ImageValidationError(
            f"Invalid image format. Allowed: {', '.join(settings.ALLOWED_FORMATS)}"
        )
    
    # Read file contents
    contents = await file.read()
    
    # Check file size
    if len(contents) > max_size_bytes:
        raise ImageValidationError(
            f"Image too large. Maximum size: {settings.MAX_IMAGE_SIZE_MB}MB"
        )
    
    # Check if file is empty
    if len(contents) == 0:
        raise ImageValidationError("Image file is empty")
    
    return contents
