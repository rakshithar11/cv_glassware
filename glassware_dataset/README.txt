GLASSWARE DATASET ORGANISATION

This is an organisation/annotation-preparation archive, NOT a fully labelled YOLO training dataset.

Unique image files included: 125
Exact byte-identical duplicates omitted from image collection: 0

Folders:
- segmentation_images/: unique source images for segmentation annotation. They are not all annotated yet.
- pilot_annotations/: original CVAT pilot annotation export (10 labels and data.yaml).
- metadata/image_inventory.csv: source path, capture category and checksum for each included image.
- metadata/exact_duplicates.csv: exact duplicates omitted.
- measurement_candidates.csv: conservative candidates for later measurement review.

IMPORTANT:
1. Only 10 pilot annotations are included. Do NOT train YOLO on unlabelled images. Annotate remaining images in CVAT first.
2. Measurement candidates are not certified measurement images. Manually verify upright pose, camera alignment, complete boundaries, scale reference in the same measurement plane, and absence of perspective distortion.
3. Calibration/reference images are not automatically scale-calibrated merely because a ruler is visible.
4. All supplied photos show the same physical flask (as described in the project context); performance on other specimens is not established.
5. Exact duplicate detection uses SHA-256 byte identity only; visually similar/recompressed images may remain and should be reviewed before splitting train/validation/test.
6. The existing 21-image pilot training split is separate and should remain untouched.
