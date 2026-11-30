# Export check: annotated dataset exported from Contour

- 6 photos taken by the author (no people, no location data in the files)
- 7 labels: book, bottle, bread, bicycle, bag, wallet, shoe
- 10 reviewed objects: 2 polygons drawn by hand, 8 outlined with SAM and checked
- Format: COCO (`annotations/unsplit.json`), images in `images/unsplit/`
- Exported with the app's COCO export (only images marked reviewed); `export_report.json`
  is the app's own export summary

Load it with any COCO reader, for example:

```python
from pycocotools.coco import COCO
coco = COCO("annotations/unsplit.json")
```
