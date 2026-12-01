from datetime import datetime

from pydantic import BaseModel, Field, field_validator


SUPPORTED_CAMERA_SCHEMES = ('rtsp://', 'rtsps://', 'http://', 'https://', 'usb://', 'camera://', 'webcam://', 'adb://')


def validate_camera_source(value: str | None) -> str | None:
    if value:
        normalized = value.strip()
        if not normalized.lower().startswith(SUPPORTED_CAMERA_SCHEMES):
            raise ValueError('source must use RTSP, RTSPS, HTTP, HTTPS, USB, camera, webcam, or ADB scheme')
        return normalized
    return value


class CameraIn(BaseModel):
    id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    zone: str | None = None
    direction: str | None = None
    active: bool = True
    stream_url: str | None = Field(default=None, max_length=2048)

    @field_validator('stream_url')
    @classmethod
    def validate_stream_url(cls, value):
        return validate_camera_source(value)

class CameraUpdate(BaseModel):
    zone: str | None = None
    direction: str | None = None
    active: bool | None = None
    stream_url: str | None = Field(default=None, max_length=2048)

    @field_validator('stream_url')
    @classmethod
    def validate_stream_url(cls, value):
        return validate_camera_source(value)


class EventIn(BaseModel):
    id: str = Field(pattern=r'^[A-Za-z0-9_-]{8,128}$')
    camera_id: str
    occurred_at: datetime
    event_type: str
    payload: dict = Field(default_factory=dict)

class TrafficQuery(BaseModel):
    camera_id: str | None = None
    start: datetime | None = None
    end: datetime | None = None
    limit: int = Field(default=100, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)

class ModelIn(BaseModel):
    id: str
    stage: str
    version: str
    artifact_uri: str
    metadata_json: dict = Field(default_factory=dict)

class TrackletOut(BaseModel):
    id: str
    camera_id: str
    video_id: str
    local_track_id: int
    start_time: datetime
    end_time: datetime
    payload: dict = Field(default_factory=dict)

class InferenceVideoRequest(BaseModel):
    camera_id: str
    video_path: str
    conf_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.5, ge=0.1, le=0.9)
    processing_fps: float = Field(default=5.0, ge=0.1, le=60.0)
    original_name: str | None = None

class InferenceVideoResponse(BaseModel):
    status: str
    camera_id: str
    video_id: str
    frames_processed: int
    source_frames: int = 0
    source_fps: float = 0.0
    processing_fps: float = 0.0
    tracklets_count: int
    events_count: int
    duration_seconds: float
    model_version: str
    video_url: str | None = None


class VideoJobResponse(BaseModel):
    id: str
    status: str
    progress: int
    camera_id: str
    original_name: str
    result: dict | None = None
    error: str | None = None
    created_at: str
    updated_at: str

class DetectionItem(BaseModel):
    box: list[float]
    confidence: float
    class_id: int
    class_name: str

class InferenceFrameRequest(BaseModel):
    camera_id: str
    detections: list[DetectionItem]
    frame_index: int = 0
    timestamp: datetime | None = None

class InferenceFrameResponse(BaseModel):
    camera_id: str
    frame_index: int
    events_generated: int
    active_tracks: int
