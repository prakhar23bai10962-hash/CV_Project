import cv2
import numpy as np
import os

def create_synthetic_image(output_path):
    # Create a dark background (like a table)
    bg = np.zeros((800, 1000, 3), dtype="uint8")
    bg[:] = (40, 40, 40) # Dark gray table
    
    # Create a white document
    doc_width, doc_height = 400, 600
    doc = np.ones((doc_height, doc_width, 3), dtype="uint8") * 240 # slightly off-white
    
    # Add some text to the document
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(doc, "VITyarthi Assignment", (30, 80), font, 1, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(doc, "Computer Vision Capstone", (30, 140), font, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    
    # Add some lines simulating text
    for y in range(200, 500, 30):
        cv2.line(doc, (40, y), (360, y), (50, 50, 50), 2)
        
    cv2.rectangle(doc, (40, 520), (150, 550), (0, 0, 200), -1) # Red box
    cv2.putText(doc, "SIGNATURE", (45, 540), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Now simulate perspective distortion
    # Document original points
    pts1 = np.float32([[0, 0], [doc_width, 0], [0, doc_height], [doc_width, doc_height]])
    
    # Warped points on the table (add skew and rotation)
    pts2 = np.float32([[200, 150], [700, 100], [150, 650], [800, 750]])
    
    # Get arbitrary perspective transform matrix
    M = cv2.getPerspectiveTransform(pts1, pts2)
    
    # Warp the document onto the background
    warped_doc = cv2.warpPerspective(doc, M, (1000, 800))
    
    # Create a mask for the warped document
    mask = cv2.warpPerspective(np.ones((doc_height, doc_width), dtype="uint8")*255, M, (1000, 800))
    mask_inv = cv2.bitwise_not(mask)
    
    # Combine background and warped document
    bg_bg = cv2.bitwise_and(bg, bg, mask=mask_inv)
    bg_fg = cv2.bitwise_and(warped_doc, warped_doc, mask=mask)
    
    final_img = cv2.add(bg_bg, bg_fg)
    
    cv2.imwrite(output_path, final_img)
    print(f"[*] Synthetic image created at: {output_path}")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    create_synthetic_image("data/sample_doc.jpg")
