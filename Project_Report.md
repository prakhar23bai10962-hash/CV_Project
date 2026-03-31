# Project Report: SmartDoc Scanner (Perspective Correction and Enhancement)

**Course:** Computer Vision  
**Assignment:** Bring Your Own Project (BYOP) Capstone  

---

## 1. Problem Statement

In an increasingly digital world, the rapid digitization of physical documents using smartphones has become highly common. However, taking photos of documents with a mobile device typically results in subpar outputs. Problems commonly observed include:
- **Perspective Distortion:** When the camera isn’t perfectly parallel to the document, the image shape is trapezoidal rather than rectangular.
- **Uneven Lighting and Shadows:** Indoor and overhead lighting casts irregular shadows on the document, decreasing contrast.
- **Background Clutter:** The document is often resting on a table or surface that distracts from the core text.

These issues make printing directly from a phone photo look unprofessional, waste printer toner on dark shadows, and cause poor performance when fed into Optical Character Recognition (OCR) engines.

## 2. Approach and Solution

To address this, I built the **SmartDoc Scanner**, a computer vision pipeline that replicates the core functionality of smartphone scanner apps (like CamScanner or Adobe Scan). My solution automatically detects the document boundaries, applies a geometric transformation to flatten it, and cleans up the contrast.

The process leverages the following Computer Vision techniques covered in this course:

1. **Preprocessing (Grayscale & Blurring):**
   The image is converted to grayscale to drop color channels, which simplifies edge detection. A Gaussian filter (`5x5 kernel`) reduces high-frequency noise that could cause false edges.
   
2. **Edge Detection (Canny Algorithm):**
   I applied the Canny edge detector to find intensity gradients. This reliably highlights the boundaries of the paper against the contrasting background surface.
   
3. **Contour Extraction:**
   Using OpenCV’s `findContours`, the algorithm searches for closed loops, keeping only the largest ones by area. The contours are geometrically approximated using the Ramer-Douglas-Peucker algorithm (`cv2.approxPolyDP`) to simplify the shape. If a contour has exactly four vertices, the algorithm assumes the document has been located.

4. **Perspective Transformation applied via Homography:**
   Once the four corners are found, they are ordered (top-left, top-right, bottom-right, bottom-left). Using Euclidean distance, the document's true dimensions are estimated. An affine perspective matrix ($3 \times 3$) is then computed using `cv2.getPerspectiveTransform` mapping the original coordinates to a flat top-down $N \times M$ grid. `cv2.warpPerspective` completes the flattening process.

5. **Image Enhancement (Adaptive Thresholding):**
   A global threshold fails when there are lighting gradients across the page. So, Adaptive Gaussian Thresholding is executed. It calculates the threshold for small neighboring regions independently, eliminating dark shadows and returning a clean, high-contrast, black-and-white output.

## 3. Key Decisions Made

- why **Canny** over **Sobel**? 
  Sobel is highly sensitive to noise and captures directional gradients separately (X and Y). Canny uses Sobel internally but includes non-maximum suppression and hysteresis thresholding, making the resulting document boundaries thin, continuous, and robust.
- why **Adaptive Thresholding** over **Otsu's Thresholding**? 
  Otsu's method finds a global optimal threshold by minimizing intra-class variance. If the table is bright in one corner and shadowed in another, a global threshold results in massive black blobs on the shadowed side. Adaptive Thresholding solves this spatial inconsistency beautifully.
- **Simplifying Polygon Shapes:**
  Raw contour boundaries are jagged. Passing an epsilon value (`0.02 * perimeter`) to `approxPolyDP` guarantees we discard micro-variations along the straight edges of a piece of paper, yielding exactly four clean corners.

## 4. Challenges Faced

The primary challenge encountered was determining the proper *corner ordering* for the perspective transform. If coordinates were passed haphazardly (e.g., bottom-left matched to top-left), the output image would twist or flip like an hourglass.
This was mitigated by writing a mathematical helper function (`order_points`) that computes coordinate differences and sums. The top-left corner naturally has the smallest $(x + y)$ sum while the bottom-right has the maximum.

## 5. Learnings and Conclusion

By building the SmartDoc Scanner, I transformed abstract mathematical concepts (like Homography arrays and image gradients) into an incredibly practical, usable tool. The project demonstrates that with intelligent application of classical Computer Vision algorithms, deep learning models are not strictly necessary to solve geometric structural problems in real images. It underscores the robustness of the OpenCV ecosystem for edge computing.
