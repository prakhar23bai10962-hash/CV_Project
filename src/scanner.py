import cv2
import numpy as np
import argparse
import os

def order_points(pts):
    """
    Initializes a list of coordinates that will be ordered such that 
    the first entry in the list is the top-left, the second entry is 
    the top-right, the third is the bottom-right, and the fourth is 
    the bottom-left.
    """
    rect = np.zeros((4, 2), dtype="float32")
    
    # The top-left point will have the smallest sum, whereas
    # the bottom-right point will have the largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    # Compute the difference between the points:
    # the top-right point will have the smallest difference,
    # whereas the bottom-left will have the largest difference
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    
    return rect

def four_point_transform(image, pts):
    """
    Computes the perspective transform matrix and then applies it
    to obtain the top-down, 'birds-eye' view of the document.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    
    # Compute the width of the new image
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    
    # Compute the height of the new image
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    
    # Construct our destination points
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    
    # Calculate the perspective transform matrix and warp
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    
    return warped

def scan_document(image_path, output_path):
    print(f"[*] Processing image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"[!] Error: Unable to load image at {image_path}")
        return False
        
    # Resize the image to speed up processing while keeping the aspect ratio
    ratio = image.shape[0] / 500.0
    orig = image.copy()
    image = cv2.resize(image, (int(image.shape[1] / ratio), 500))
    
    # Convert to grayscale and blur it slightly
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Edge detection
    edged = cv2.Canny(gray, 75, 200)
    
    # Find contours in the edged image, keeping only the largest ones
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    
    screenCnt = None
    # Loop over the contours
    for c in contours:
        # Approximate the contour
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        
        # If our approximated contour has four points, we can assume we found the screen/document
        if len(approx) == 4:
            screenCnt = approx
            break
            
    if screenCnt is None:
        print("[!] Error: Could not find document outline. Try a different image.")
        return False
        
    print("[*] Document outline found.")
    
    # Apply the four point transform to obtain a top-down view of the original image
    # (Multiply the contour (x, y)-coordinates by the resize ratio because they were found on the resized image)
    warped = four_point_transform(orig, screenCnt.reshape(4, 2) * ratio)
    
    # Convert the warped image to grayscale
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    
    # Apply adaptive thresholding to give it that 'black and white' scanned look
    # Binarize the image to clear out shadows and background
    T = cv2.adaptiveThreshold(warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY, 11, 2)
    
    # Save the scanned result
    cv2.imwrite(output_path, T)
    print(f"[*] Scanned document saved to: {output_path}")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scan a document from an image to a scanned black & white version.")
    parser.add_argument("-i", "--image", required=True, help="Path to the input image")
    parser.add_argument("-o", "--output", required=True, help="Path to the output image")
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    scan_document(args.image, args.output)
