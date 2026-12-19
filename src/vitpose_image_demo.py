from PIL import Image
import cv2
from src.pose import pose_annotator, pose_processor
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

#handling input
image_paths = ["../images/vlcsnap-2026-08-28-15h45m41s635.png",
               "../images/vlcsnap-2026-08-28-15h46m19s974.png",
               "../images/vlcsnap-2026-08-28-15h46m36s217.png",
               "../images/vlcsnap-2026-08-28-15h46m51s962.png",
               "../images/vlcsnap-2026-08-28-15h47m01s430.png",
               "../images/vlcsnap-2026-08-28-15h47m21s505.png",
               "../images/vlcsnap-2026-08-28-15h47m37s092.png",
               "../images/vlcsnap-2026-08-28-15h47m55s513.png",
               "../images/vlcsnap-2026-08-28-15h48m00s941.png"
               ]

logger.debug("Opening image")

images = [Image.open(image_path).convert("RGB") for image_path in image_paths]

logger.debug("Done opening image")

logger.debug("Processing image")

processor = pose_processor.PoseProcessor()

image_pose_results = [processor.process_frame(image) for image in images]

logger.debug("Done processing image")

logger.debug("Annotating image")

annotator = pose_annotator.PoseAnnotator()

annotated_bgrs = [annotator.annotate_pose(image, image_pose_result) for image, image_pose_result in zip(images, image_pose_results)]

logger.debug("Done annotating image")

for index, annotated_bgr in enumerate(annotated_bgrs):
    cv2.imwrite(f'../out/image/annotated_output{index}.jpg', annotated_bgr)