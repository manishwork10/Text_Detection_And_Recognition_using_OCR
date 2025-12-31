#!/usr/bin/env python3
"""
Smart Text Detection & OCR for Raspberry Pi 4
Based on text_detection.py with sorting logic from combined_east_tesseract.py
Optimized for performance and readability.
"""

import numpy as np
import cv2 as cv
import math
import argparse
import pytesseract
from collections import deque, Counter
from datetime import datetime

# ------------------------- Configuration -------------------------

# Smoothing buffer size: Higher = more stable but slower reaction
BUFFER_SIZE = 3 
MIN_BOX_SIZE = 20  # Minimum width/height to filter noise

# ------------------------- Helper Functions -------------------------

def is_valid_text(text):
    """Filter out noise - skip single chars or symbols only."""
    text = text.strip()
    if len(text) == 0: return False
    if len(text) == 1 and not text.isalnum(): return False
    # Check if mostly alphanumeric
    if sum(1 for c in text if c.isalnum()) == 0: return False
    return True

def smooth_text_recognition(box_id, recognized_text):
    """
    Stabilize OCR output over frames.
    Only returns text if it appears consistently in the buffer.
    """
    if box_id not in text_buffer:
        text_buffer[box_id] = deque(maxlen=BUFFER_SIZE)
    
    if recognized_text.strip():
        text_buffer[box_id].append(recognized_text.strip())
    
    if text_buffer[box_id]:
        # Return the most common text in the buffer
        counts = Counter(text_buffer[box_id])
        return counts.most_common(1)[0][0]
    return ""

def fourPointsTransform(frame, vertices):
    """Perspective transform to straighten text region."""
    vertices = np.asarray(vertices)
    outputSize = (100, 32)
    targetVertices = np.array([
        [0, outputSize[1] - 1],
        [0, 0],
        [outputSize[0] - 1, 0],
        [outputSize[0] - 1, outputSize[1] - 1]], dtype="float32")
    rotationMatrix = cv.getPerspectiveTransform(vertices, targetVertices)
    result = cv.warpPerspective(frame, rotationMatrix, outputSize)
    return result

def decodeBoundingBoxes(scores, geometry, scoreThresh):
    """Decodes EAST neural network output into rotated rectangles."""
    detections = []
    confidences = []
    
    height = scores.shape[2]
    width = scores.shape[3]
    
    for y in range(0, height):
        scoresData = scores[0][0][y]
        x0_data = geometry[0][0][y]
        x1_data = geometry[0][1][y]
        x2_data = geometry[0][2][y]
        x3_data = geometry[0][3][y]
        anglesData = geometry[0][4][y]
        
        for x in range(0, width):
            score = scoresData[x]
            if (score < scoreThresh):
                continue

            offsetX = x * 4.0
            offsetY = y * 4.0
            angle = anglesData[x]

            cosA = math.cos(angle)
            sinA = math.sin(angle)
            h = x0_data[x] + x2_data[x]
            w = x1_data[x] + x3_data[x]

            offset = ([offsetX + cosA * x1_data[x] + sinA * x2_data[x],
                       offsetY - sinA * x1_data[x] + cosA * x2_data[x]])

            p1 = (-sinA * h + offset[0], -cosA * h + offset[1])
            p3 = (-cosA * w + offset[0], sinA * w + offset[1])
            center = (0.5 * (p1[0] + p3[0]), 0.5 * (p1[1] + p3[1]))
            
            detections.append((center, (w, h), -1 * angle * 180.0 / math.pi))
            confidences.append(float(score))

    return [detections, confidences]

# ------------------------- Main Execution -------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart OCR for Pi 4 with Sorting")
    parser.add_argument('--input', help='Path to image or video. Skip for webcam.')
    parser.add_argument('--model', '-m', required=True, help='Path to EAST .pb model')
    # Adjust width/height to match your camera aspect ratio (e.g., 320x240 for 4:3)
    # to prevent text squishing.
    parser.add_argument('--width', type=int, default=320, help='Network input width')
    parser.add_argument('--height', type=int, default=320, help='Network input height')
    parser.add_argument('--thr', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--nms', type=float, default=0.4, help='NMS threshold')
    args = parser.parse_args()

    confThreshold = args.thr
    nmsThreshold = args.nms
    
    # ------------------------- START FIX -------------------------
    # EAST Network Requirement: Dimensions MUST be multiples of 32.
    # If the user provides 240, we force it to 224 (floor) to prevent crash.
    inpWidth = (args.width // 32) * 32
    inpHeight = (args.height // 32) * 32
    
    if inpWidth != args.width or inpHeight != args.height:
        print(f"⚠ Warning: Input size adjusted from {args.width}x{args.height} to {inpWidth}x{inpHeight} (Must be multiple of 32)")
    # ------------------------- END FIX -------------------------

    # Initialize Buffers
    text_buffer = {}
    
    # Load Network
    print("Loading EAST model...")
    detector = cv.dnn.readNet(args.model)
    
    # OPTIMIZATION: Try to use OpenCL if available (Pi 4 VideoCore VI)
    # If this causes errors, comment these two lines out.
    try:
        detector.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        detector.setPreferableTarget(cv.dnn.DNN_TARGET_OPENCL)
        print("✓ OpenCL acceleration enabled")
    except:
        print("⚠ OpenCL not available, falling back to CPU")

    outNames = ["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"]
    
    kWinName = "Smart OCR - Press 's' to Scan & Save"
    cv.namedWindow(kWinName, cv.WINDOW_NORMAL)
    
    cap = cv.VideoCapture(args.input if args.input else 0)
    
    print("\n-------------------------------")
    print("   SYSTEM READY")
    print("-------------------------------")
    print("Aim camera at text.")
    print("Press 's' to scan and sort text.")
    print("Press 'q' to quit.")
    print("-------------------------------\n")

    while True:
        hasFrame, frame = cap.read()
        if not hasFrame:
            # End of video
            if args.input: cv.waitKey(0)
            break

        # 1. Resize for Network (Aspect Ratio Logic)
        # We calculate ratio to map boxes back to original image later
        height_ = frame.shape[0]
        width_ = frame.shape[1]
        rW = width_ / float(inpWidth)
        rH = height_ / float(inpHeight)

        # Prepare blob
        blob = cv.dnn.blobFromImage(frame, 1.0, (inpWidth, inpHeight), 
                                    (123.68, 116.78, 103.94), True, False)
        detector.setInput(blob)
        
        # 2. Inference
        outs = detector.forward(outNames)
        scores = outs[0]
        geometry = outs[1]
        
        # 3. Decode & NMS
        [boxes, confidences] = decodeBoundingBoxes(scores, geometry, confThreshold)
        indices = cv.dnn.NMSBoxesRotated(boxes, confidences, confThreshold, nmsThreshold)

        # Storage for sorting logic: list of (y, x, text)
        current_frame_entries = []

        # 4. Process Detections
        if len(indices) > 0:
            for i in indices:
                # OpenCV version compatibility for indices
                box_idx = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
                
                # Get rotated rectangle points
                vertices = cv.boxPoints(boxes[box_idx])
                
                # Scale coordinates back to original image size
                for j in range(4):
                    vertices[j][0] *= rW
                    vertices[j][1] *= rH

                # Simple box validation (size check)
                width_box = np.linalg.norm(vertices[1] - vertices[0])
                height_box = np.linalg.norm(vertices[3] - vertices[0])
                if width_box < MIN_BOX_SIZE or height_box < MIN_BOX_SIZE:
                    continue

                # Extract text region
                cropped = fourPointsTransform(frame, vertices)
                
                # 5. Preprocessing for OCR
                # Upscale for better Tesseract performance
                h, w = cropped.shape[:2]
                if w < 20 or h < 10: continue # Skip tiny crops

                # Upscale 3x
                cropped_upscaled = cv.resize(cropped, (w * 3, h * 3), interpolation=cv.INTER_CUBIC)
                gray = cv.cvtColor(cropped_upscaled, cv.COLOR_BGR2GRAY)
                
                # Binarization (Thresholding)
                # This significantly improves accuracy on Raspberry Pi
                _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)

                # 6. OCR
                # PSM 7 = Treat image as a single text line
                # OEM 1 = LSTM Neural Net only (faster than legacy)
                config = '--psm 7 --oem 1 -l eng'
                raw_text = pytesseract.image_to_string(binary, config=config).strip()

                if is_valid_text(raw_text):
                    # Smooth recognition
                    stable_text = smooth_text_recognition(box_idx, raw_text)
                    
                    if stable_text:
                        # Store for sorting: (Y_coordinate, X_coordinate, Text)
                        # We use the top-left vertex [0] as the anchor point
                        current_frame_entries.append((vertices[0][1], vertices[0][0], stable_text))
                        
                        # Visual Output
                        # Draw text slightly above the box
                        cv.putText(frame, stable_text, (int(vertices[0][0]), int(vertices[0][1]) - 5),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Draw Bounding Box
                for j in range(4):
                    p1 = (int(vertices[j][0]), int(vertices[j][1]))
                    p2 = (int(vertices[(j + 1) % 4][0]), int(vertices[(j + 1) % 4][1]))
                    cv.line(frame, p1, p2, (0, 255, 0), 2)

        # 7. Display
        cv.imshow(kWinName, frame)
        
        key = cv.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # ---------------- SAVE & SORT LOGIC ----------------
            if current_frame_entries:
                # Sort by Y (top to bottom), then X (left to right)
                current_frame_entries.sort(key=lambda x: (x[0], x[1]))
                
                # Extract texts
                extracted_texts = [entry[2] for entry in current_frame_entries]
                
                # Join with spaces
                full_text = " ".join(extracted_texts)
                
                print("\n" + "="*40)
                print("EXTRACTED & SORTED TEXT:")
                print("="*40)
                print(full_text)
                print("="*40)
                
                # Save to file
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                try:
                    with open("ocr_results.txt", "a") as f:
                        f.write(f"\n--- Scan: {timestamp} ---\n")
                        f.write(full_text)
                        f.write("\n")
                    print("✓ Saved to ocr_results.txt")
                except Exception as e:
                    print(f"Error saving file: {e}")
                
                # Pause to show result
                cv.waitKey(1000) 
            else:
                print("No text detected to save.")

    cap.release()
    cv.destroyAllWindows()