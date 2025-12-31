import numpy as np
from scipy.ndimage import label, find_objects
from scipy.ndimage import gaussian_filter
import cv2
from matplotlib import pyplot as plt
from skimage.measure import label as sk_label, regionprops
from scipy.ndimage import binary_fill_holes
from skimage.morphology import binary_closing, disk

from stonesoup.detector._video import _VideoAsyncBoxDetector
from stonesoup.base import Property
from stonesoup.types.array import StateVector
from stonesoup.types.detection import Detection, GaussianDetection

class CentroidDetector(_VideoAsyncBoxDetector):
    """
    CentroidDetector

    Grayscale blob detector for Stone Soup video frames.

    Generates detections as bounding boxes with intensity:
        [x, y, w, h, I]

    """

    thresh_low: float = Property(
        default=200,
        doc="Lower threshold for binarization (bright-spot assumption)"
    )

    smallest_blob: float = Property(
        default=3,
        doc="Smallest detectable blob area"
    )

    max_num_blobs: int = Property(
        default=10,
        doc="Maximum number of blobs to return"
    )

    single_track: int = Property(
        default=True,
        doc="Is single track tracker?"
    )

    def set_tracks(self, tracks):
        self.tracks = tracks

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tracks = []  # optional feedback from tracker

    def _get_detections_from_frame(self, frame):

        img_raw = frame.pixels

        # ========= Preprocessing ===========

        # Convert to grayscale if needed
        if img_raw.ndim == 3:
            img_raw = img_raw.mean(axis=2)

        # Apply Gaussian blur
        img = cv2.GaussianBlur(img_raw.astype(np.uint8),(3,3),0)
                                           
        # Apply Sobel operator
        sobelx = cv2.Sobel(img_raw, cv2.CV_64F, 1, 0, ksize=3)  # Horizontal edges
        sobely = cv2.Sobel(img_raw, cv2.CV_64F, 0, 1, ksize=3)  # Vertical edges
        
        # Compute gradient magnitude
        img = cv2.magnitude(sobelx, sobely)
        
        # Convert to uint8
        img = cv2.convertScaleAbs(img)

        # ========== Hot Spot Binarization ==========

        binary = np.zeros_like(img, dtype=bool)

        binary = img > self.thresh_low 
        binary = binary_fill_holes(binary)
        binary = binary_closing(binary, disk(2))
        
        cv2.imshow("Processed Image", img)
        cv2.imshow("Binarized Image", binary.astype(np.uint8) * 255)
        cv2.waitKey(1)

        # Binarization failed
        if not np.any(binary):
            return set()

        # ========== Blob analysis -> detections =======

        labeled = sk_label(binary, connectivity=2)
        regions = regionprops(labeled, intensity_image=img_raw)

        if not regions:
            return set()

        detections = []

        for region in regions:

            # Get properties
            area = region.area
            # Discard too small regions
            if area < self.smallest_blob:
                continue
            y, x = region.centroid
            minr, minc, maxr, maxc = region.bbox
            w = maxc - minc
            h = maxr - minr
            I = region.mean_intensity

            detection = Detection(
                state_vector=StateVector([x, y, w, h, I]),
                timestamp=frame.timestamp,
                metadata={"area": area}
            )

            detections.append(detection)

        # Sort detections by intensity
        detections.sort(key=lambda d: d.state_vector[4], reverse=True)

        # If single track mode, return first detection only, at init
        if self.single_track and self.tracks == []:
            return {detections[0]}

        return set(detections[:self.max_num_blobs])