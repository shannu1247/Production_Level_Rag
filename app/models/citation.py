"""Pydantic model for document citations."""

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A citation pointing back to a source document and page."""

    source: str = Field(
        ...,
        description="The filename or path of the source document.",
    )
    page: int | str = Field(
        default="Unknown",
        description="The page number in the source document.",
    )
