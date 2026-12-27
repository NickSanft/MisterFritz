"""An answer out of the documents, and what it is from (plan 28, F29). Apart
from document_engine, which takes seconds to import."""
from typing import NamedTuple


class Source(NamedTuple):
    file: str
    where: str          # "page 14", or nothing where the file has no such thing
    passage: str

    def __str__(self) -> str:
        return f"{self.file}, {self.where}" if self.where else self.file


class Found(NamedTuple):
    said: str
    sources: tuple[Source, ...] = ()        # what the answer was made from


def from_these(sources: tuple[Source, ...], between: str = "; ") -> str:
    """Each once, however many passages of it there are."""
    return f"From {between.join(dict.fromkeys(map(str, sources)))}"
