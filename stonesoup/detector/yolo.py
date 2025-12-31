from pathlib import Path
import numpy as np

from ultralytics import YOLO

from stonesoup.detector._video import _VideoAsyncBoxDetector
from stonesoup.base import Property
from stonesoup.types.array import StateVector
from stonesoup.types.detection import Detection


class YOLOBoxObjectDetector(_VideoAsyncBoxDetector):
    """
    YOLOBoxObjectDetector

    A YOLOv8-based object detector for Stone Soup video frames.

    Generates detections as bounding boxes in the form:
        [x, y, w, h]

    Metadata fields:
    - raw_box: [x1, y1, x2, y2]
    - class: {"id": int, "name": str}
    - score: confidence score in (0, 1]
    """

    model_path: Path = Property(
        doc="Path to YOLOv8 model file (e.g. yolov8n.pt)"
    )

    confidence_threshold: float = Property(
        default=0.25,
        doc="Minimum confidence threshold for detections"
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Load YOLO model
        self.model = YOLO(str(self.model_path))

        # Class names dict: {id: name}
        self.class_names = self.model.names

    def _get_detections_from_frame(self, frame):
        # Run YOLO inference
        results = self.model(
            frame.pixels,
            conf=self.confidence_threshold,
            verbose=False
        )[0]

        detections = set()

        if results.boxes is None:
            return detections

        frame_height, frame_width, _ = frame.pixels.shape

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            score = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = self.class_names[class_id]

            # Convert to Stone Soup format
            state_vector = StateVector([
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ])

            metadata = {
                "raw_box": np.array([x1, y1, x2, y2]),
                "class": {
                    "id": class_id,
                    "name": class_name
                },
                "score": score
            }

            detection = Detection(
                state_vector=state_vector,
                timestamp=frame.timestamp,
                metadata=metadata
            )

            detections.add(detection)

        return detections
