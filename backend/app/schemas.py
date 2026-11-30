"""Request bodies. Shape and type checks live here; checks that need the image
(boundaries, mask size, project classes) are in validation.py."""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

UID_PATTERN = r"^[A-Za-z0-9_-]{6,64}$"


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    classes: list[str] = Field(default_factory=list)


class ClassCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class RLE(BaseModel):
    size: list[int] = Field(min_length=2, max_length=2)
    counts: str = Field(min_length=1)


class AnnotationIn(BaseModel):
    uid: str = Field(pattern=UID_PATTERN)
    class_id: int
    kind: Literal["bbox", "polygon", "mask"]
    x: Optional[float] = None
    y: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None
    polygon: Optional[list[list[float]]] = None
    rle: Optional[RLE] = None
    origin: Literal["manual", "sam"] = "manual"
    suggestion_uid: Optional[str] = None
    edited: bool = False
    derived_from: Optional[dict] = None


class AnnotationsPut(BaseModel):
    annotations: list[AnnotationIn]


class StatusPut(BaseModel):
    status: Literal["new", "in_progress", "done"]
    empty_confirmed: bool = False


class SplitPut(BaseModel):
    split: Optional[Literal["train", "val", "test"]] = None


class TagsPut(BaseModel):
    class_ids: list[int]


class TrialCreate(BaseModel):
    uid: str = Field(pattern=UID_PATTERN)
    project_id: int
    participant: str = Field(min_length=1, max_length=50)
    mode: Literal["manual", "assisted"]
    note: Optional[str] = Field(default=None, max_length=500)


class EventIn(BaseModel):
    uid: str = Field(pattern=UID_PATTERN)
    trial_uid: Optional[str] = None
    participant: Optional[str] = None
    session_id: Optional[str] = None
    mode: Optional[Literal["manual", "assisted", "free"]] = None
    image_id: Optional[int] = None
    annotation_uid: Optional[str] = None
    suggestion_uid: Optional[str] = None
    ts: float
    kind: str = Field(min_length=1, max_length=50)
    payload: Optional[dict] = None


class EventsPost(BaseModel):
    events: list[EventIn] = Field(max_length=1000)


class SamRequest(BaseModel):
    points: list[list[float]] = Field(default_factory=list)
    labels: list[int] = Field(default_factory=list)   # 1 = object, 0 = not object
    box: Optional[list[float]] = None                 # [x0, y0, x1, y1]
    variant: Literal["raw", "enhanced"] = "raw"
    parent_uid: Optional[str] = None                  # previous suggestion being refined
    trial_uid: Optional[str] = None
    detection_uid: Optional[str] = None               # detector box this outline was made from

    @field_validator("labels")
    @classmethod
    def labels_binary(cls, v):
        if any(l not in (0, 1) for l in v):
            raise ValueError("labels must be 0 or 1")
        return v


class Decision(BaseModel):
    decision: Literal["accepted", "rejected"]
    annotation_uid: Optional[str] = None


class MaskToPolygon(BaseModel):
    rle: RLE
    simplify: float = Field(default=1.0, ge=0, le=10)


class DetectRequest(BaseModel):
    class_ids: Optional[list[int]] = None             # None = all labels of the project
    threshold: float = Field(0.30, ge=0.05, le=0.95)
    variant: Literal["raw", "enhanced"] = "raw"
    trial_uid: Optional[str] = None


class DetectionDecision(BaseModel):
    decision: Literal["rejected"]


class CoverChoice(BaseModel):
    image_ids: list[int] = Field(default_factory=list)
