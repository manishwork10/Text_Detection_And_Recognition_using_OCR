#!/usr/bin/env python3
"""
Combined EAST Detection + Tesseract OCR
Uses EAST to detect text regions, then applies Tesseract for accurate recognition
Processes individual detections for better results
"""

import cv2 as cv
import numpy as np
import pytesseract
from pytesseract import Output
import argparse
import math

def decode_predictions(scores, geometry, scoreThresh):
    detections = []
    confidences = []

    ############ CHECK DIMENSIONS AND SHAPES OF geometry AND scores ############
    assert len(scores.shape) == 4, "Incorrect dimensions of scores"
    assert len(geometry.shape) == 4, "Incorrect dimensions of geometry"
    assert scores.shape[0] == 1, "Invalid dimensions of scores"
    assert geometry.shape[0] == 1, "Invalid dimensions of geometry"
    assert scores.shape[1] == 1, "Invalid dimensions of scores"
    assert geometry.shape[1] == 5, "Invalid dimensions of geometry"
    assert scores.shape[2] == geometry.shape[2], "Invalid dimensions of scores and geometry"
    assert scores.shape[3] == geometry.shape[3], "Invalid dimensions of scores and geometry"
    height = scores.shape[2]
    width = scores.shape[3]
    for y in range(0, height):

        # Extract data from scores
        scoresData = scores[0][0][y]
        x0_data = geometry[0][0][y]
        x1_data = geometry[0][1][y]
        x2_data = geometry[0][2][y]
        x3_data = geometry[0][3][y]
        anglesData = geometry[0][4][y]

        for x in range(0, width):
            score = scoresData[x]

            # If score is lower than threshold score, move to next x
            if (score < scoreThresh):
                continue

            # Calculate offset
            offsetX = x * 4.0
            offsetY = y * 4.0
            angle = anglesData[x]

            # Calculate cos and sin of angle
            cosA = math.cos(angle)
            sinA = math.sin(angle)
            h = x0_data[x] + x2_data[x]
            w = x1_data[x] + x3_data[x]

            # Calculate offset
            offset = ([offsetX + cosA * x1_data[x] + sinA * x2_data[x],
                       offsetY - sinA * x1_data[x] + cosA * x2_data[x]])

            # Find points for rectangle
            p1 = (-sinA * h + offset[0], -cosA * h + offset[1])
            p3 = (-cosA * w + offset[0], sinA * w + offset[1])
            center = (0.5 * (p1[0] + p3[0]), 0.5 * (p1[1] + p3[1]))

            detections.append((center, (w, h), -1 * angle * 180.0 / math.pi))
            confidences.append(float(score))

    return [detections, confidences]

def process_frame(frame, net, args):
    print("🔍 Scanning document...")

    # Prepare image for EAST
    orig = frame.copy()
    (H, W) = frame.shape[:2]

    # Resize for EAST (must be multiple of 32)
    newW, newH = args.width, args.height
    rW = W / float(newW)
    rH = H / float(newH)

    frame_resized = cv.resize(frame, (newW, newH))
    (H, W) = frame_resized.shape[:2]

    # Prepare blob for EAST
    blob = cv.dnn.blobFromImage(frame_resized, 1.0, (W, H),
                               (123.68, 116.78, 103.94), swapRB=True, crop=False)
    net.setInput(blob)
    (scores, geometry) = net.forward(["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"])

    # Decode predictions
    [boxes, confidences] = decode_predictions(scores, geometry, args.thr)

    print(f"🔍 EAST raw detections: {len(boxes)}")

    # Filter detections (no grouping)
    filtered_detections = []
    for i, (center, (w, h), angle) in enumerate(boxes):
        if w > 20 and h > 10 and confidences[i] > 0.3:  # Basic filters
            filtered_detections.append((center, (w, h), angle, confidences[i]))

    print(f"📦 Filtered detections: {len(filtered_detections)}")

    # Process each detection individually
    display_frame = orig.copy()
    text_entries = []  # List of (y, x, text) for sorting

    for i, (center, (w, h), angle, conf) in enumerate(filtered_detections):
        x, y = center
        x, y = int(x), int(y)
        w, h = int(w), int(h)

        # Scale back to original size
        x = int(x * rW)
        y = int(y * rH)
        w = int(w * rW)
        h = int(h * rH)

        # Ensure coordinates are within bounds
        x1 = max(0, x - w//2)
        y1 = max(0, y - h//2)
        x2 = min(orig.shape[1], x + w//2)
        y2 = min(orig.shape[0], y + h//2)

        # Extract text region
        text_region = orig[y1:y2, x1:x2]

        if text_region.size > 0:
            # Upscale for better OCR
            h, w = text_region.shape[:2]
            scale_factor = 3
            upscaled = cv.resize(text_region, (w * scale_factor, h * scale_factor), interpolation=cv.INTER_CUBIC)

            # Apply OCR to the region with PSM 8 (single word/line)
            text = pytesseract.image_to_string(upscaled, config='--psm 8 --oem 1 -l eng --dpi 300').strip()

            if text and len(text) > 1 and any(c.isalnum() for c in text):
                text_entries.append((y, x, text))
                print(f"📝 Detection {i+1}: '{text}' at ({x},{y})")

                # Draw bounding box
                cv.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Draw text above the box
                display_text = text[:15] + "..." if len(text) > 15 else text
                cv.putText(display_frame, display_text, (x1, y1 - 10),
                         cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Sort text entries by position (top to bottom, left to right)
    text_entries.sort(key=lambda x: (x[0], x[1]))

    # Combine into full text
    extracted_texts = [entry[2] for entry in text_entries]
    full_text = " ".join(extracted_texts)

    # Show result
    cv.imshow("Detected Text Regions", display_frame)

    # Print all extracted text
    print("\n" + "="*60)
    print("EXTRACTED TEXT:")
    print("="*60)
    print(full_text)
    print("="*60 + "\n")

    # Save to file
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open("ocr_results.txt", "a") as f:
        f.write(f"\n--- Combined EAST+Tesseract Scan: {timestamp} ---\n")
        f.write(full_text)
        f.write("\n")

    print("✓ Saved to ocr_results.txt")
    print("Press any key to continue...\n")
    cv.waitKey(0)

def main():
    parser = argparse.ArgumentParser(description="Combined EAST Detection + Tesseract OCR")
    parser.add_argument('--model', required=True, help='Path to EAST model')
    parser.add_argument('--input', help='Path to image file. Skip for camera.')
    parser.add_argument('--width', type=int, default=320, help='Input width (multiple of 32)')
    parser.add_argument('--height', type=int, default=320, help='Input height (multiple of 32)')
    parser.add_argument('--thr', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--nms', type=float, default=0.4, help='NMS threshold')

    args = parser.parse_args()

    # Load EAST model
    net = cv.dnn.readNet(args.model)

    # Open camera or file
    if args.input:
        frame = cv.imread(args.input)
        if frame is None:
            print(f"Error: Could not load image {args.input}")
            return
        # Process the image directly
        process_frame(frame, net, args)
    else:
        cap = cv.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return

        kWinName = "EAST Detection + Tesseract OCR - Press 's' to scan, 'q' to quit"
        cv.namedWindow(kWinName, cv.WINDOW_NORMAL)

        print("🔍 Combined EAST Detection + Tesseract OCR")
        print("💡 Hold document still and press 's' to scan")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Display the frame
            cv.imshow(kWinName, frame)
            key = cv.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            elif key == ord('s'):
                process_frame(frame, net, args)

        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()