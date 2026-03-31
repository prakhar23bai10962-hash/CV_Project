# SmartDoc Scanner: Perspective Correction and Enhancement
**Computer Vision BYOP Capstone Project**

## What This Project Does
Taking photos of documents with a smartphone often results in a skewed, poorly-lit, and low-contrast image. The **SmartDoc Scanner** is an automated pipeline built with OpenCV that resolves this.

It performs the following:
1. **Edge Detection:** Finds the exact boundaries of a document lying on a surface.
2. **Perspective Warp:** 'Flattens' the document mathematically so it appears as if scanned top-down on a flatbed scanner.
3. **Adaptive Thresholding:** Removes lighting gradients and shadows, creating a high-contrast, black-and-white print output.

## Code Structure
- `src/scanner.py` - Contains the core computer vision code.
- `utils/generate_test_image.py` - An optional utility script to create a synthetic distorted image for testing.
- `data/` - Holds input geometries and output scanned documents.
- `Project_Report.md` - A structured write-up covering decisions and learnings from this course.

---

## Getting Started

### Prerequisites

You need Python 3 installed. It is highly recommended to use a virtual environment.

### 1. Install Dependencies

Install the required Computer Vision libraries via `pip` from the repository root:

```bash
pip install -r requirements.txt
```
*(This will install `numpy` and `opencv-python`)*

### 2. Basic Setup (Optional)
If you do not have an image to test with, you can generate a synthetic distorted "document on a table" by running:
```bash
python utils/generate_test_image.py
```
This script will produce `data/sample_doc.jpg`.

### 3. Usage

Run the scanner directly from the command line, passing the input image path with `-i` and the desired output image path with `-o`:

```bash
python src/scanner.py -i data/sample_doc.jpg -o data/output_scan.jpg
```

### 4. Output
If successful, the script will say `[*] Scanned document saved to: data/output_scan.jpg`.
Open the output image to see the beautifully flattened, high-contrast text ready for OCR or printing.
