"""
Document Text Recognition - Better for scanning pages and documents
Features:
- Document mode for static page scanning
- Better text stabilization
- Saves extracted text to file
- Console output of recognized text
"""

import numpy as np
import cv2 as cv
import math
import argparse
import pytesseract
from collections import deque, Counter
import time
from datetime import datetime

# Text collection for document scanning
collected_text = []
text_buffer = {}
BUFFER_SIZE = 5
MIN_BOX_SIZE = 50  # Minimum width/height to consider (filters small noise)

def smooth_text_recognition(box_id, recognized_text):
    if box_id not in text_buffer:
        text_buffer[box_id] = deque(maxlen=BUFFER_SIZE)
    
    if recognized_text.strip():
        text_buffer[box_id].append(recognized_text.strip())
    
    if text_buffer[box_id]:
        text_counts = Counter(text_buffer[box_id])
        most_common = text_counts.most_common(1)[0][0]
        return most_common
    return ""

def is_valid_text(text):
    """Filter out noise - skip single characters, special symbols only, etc."""
    text = text.strip()
    if len(text) == 0:
        return False
    if len(text) == 1 and not text.isalnum():
        return False
    # Check if it's mostly symbols/noise
    alphanumeric_count = sum(1 for c in text if c.isalnum())
    if alphanumeric_count == 0:
        return False
    return True

def is_valid_box(box):
    """Check if box is large enough to contain meaningful text"""
    # Calculate box dimensions
    width = max(abs(box[2][0] - box[0][0]), abs(box[3][0] - box[1][0]))
    height = max(abs(box[2][1] - box[0][1]), abs(box[3][1] - box[1][1]))
    return width >= MIN_BOX_SIZE and height >= 15

def fourPointsTransform(frame, vertices):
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
    detections = []
    confidences = []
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
        scoresData = scores[0][0][y]
        x0_data = geometry[0][0][y]
        x1_data = geometry[0][1][y]
        x2_data = geometry[0][2][y]
        x3_data = geometry[0][3][y]
        anglesData = geometry[0][4][y]
        for x in range(0, width):
            if scoresData[x] < scoreThresh:
                continue
            offsetX = x * 4.0
            offsetY = y * 4.0
            angle = anglesData[x]
            cos = np.cos(angle)
            sin = np.sin(angle)
            h = x0_data[x] + x2_data[x]
            w = x1_data[x] + x3_data[x]
            endX = int(offsetX + (cos * x1_data[x]) + (sin * x2_data[x]))
            endY = int(offsetY - (sin * x1_data[x]) + (cos * x2_data[x]))
            startX = int(endX - w)
            startY = int(endY - h)
            box = np.array([[startX, startY], [endX, startY], [endX, endY], [startX, endY]], dtype="float32")
            detections.append(box)
            confidences.append(scoresData[x])
    return [detections, confidences]

def save_recognized_text(text_list, filename="recognized_text.txt"):
    """Save all recognized text to file"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(filename, 'a') as f:
        f.write(f"\n--- Scanning Session: {timestamp} ---\n")
        for text in text_list:
            f.write(f"{text}\n")
    print(f"\n✓ Text saved to {filename}")

def main():
    global collected_text
    parser = argparse.ArgumentParser(description="Document Text Recognition using EAST + Tesseract")
    parser.add_argument('--input', help='Path to input image or video file. Skip to use camera.')
    parser.add_argument('--model', '-m', required=True, help='Path to EAST text detection model')
    parser.add_argument('--width', type=int, default=320, help='Width for detection (multiple of 32)')
    parser.add_argument('--height', type=int, default=320, help='Height for detection (multiple of 32)')
    parser.add_argument('--thr', type=float, default=0.7, help='Confidence threshold')
    parser.add_argument('--nms', type=float, default=0.4, help='NMS threshold')
    parser.add_argument('--mode', default='realtime', choices=['realtime', 'document'], 
                       help='realtime=camera, document=scan page and extract all text')
    args = parser.parse_args()

    confThreshold = args.thr
    nmsThreshold = args.nms
    inpWidth = args.width
    inpHeight = args.height
    
    detector = cv.dnn.readNet(args.model)
    
    kWinName = "Text Detection & Recognition"
    cv.namedWindow(kWinName, cv.WINDOW_NORMAL)
    
    outNames = []
    outNames.append("feature_fusion/Conv_7/Sigmoid")
    outNames.append("feature_fusion/concat_3")

    cap = cv.VideoCapture(args.input if args.input else 0)
    
    print(f"\n📋 Mode: {args.mode}")
    if args.mode == 'document':
        print("💡 Hold the document steady. Press 's' to save text, 'q' to quit")
    else:
        print("💡 Press 'q' to quit")

    frame_count = 0
    
    while cv.waitKey(1) < 0:
        hasFrame, frame = cap.read()
        if not hasFrame:
            break

        frame_count += 1
        height_ = frame.shape[0]
        width_ = frame.shape[1]
        rW = width_ / float(inpWidth)
        rH = height_ / float(inpHeight)

        blob = cv.dnn.blobFromImage(frame, 1.0, (inpWidth, inpHeight), (123.68, 116.78, 103.94), True, False)
        detector.setInput(blob)
        outs = detector.forward(outNames)

        scores = outs[0]
        geometry = outs[1]
        [boxes, confidences] = decodeBoundingBoxes(scores, geometry, confThreshold)
        
        # Convert boxes to the correct format for NMSBoxesRotated
        if len(boxes) > 0:
            boxes = [cv.RotatedRect(tuple(box[0]), tuple(box[2] - box[0]), 0) if len(box) == 4 else cv.RotatedRect((box[0][0], box[0][1]), (abs(box[2][0] - box[0][0]) * 2, abs(box[2][1] - box[0][1]) * 2), 0) for box in boxes]

        indices = cv.dnn.NMSBoxesRotated(boxes, confidences, confThreshold, nmsThreshold)
        
        for i in indices:
            if isinstance(i, (list, tuple)) and len(i) > 0:
                box_idx = i[0]
            else:
                box_idx = i
            
            vertices = cv.boxPoints(boxes[box_idx])
            
            # Check if box is large enough - skip tiny noise boxes
            original_box = [vertices[j][:] for j in range(4)]
            if not is_valid_box(original_box):
                continue
            
            for j in range(4):
                vertices[j][0] *= rW
                vertices[j][1] *= rH

            cropped = fourPointsTransform(frame, vertices)
            
            # Upscale for better OCR
            scale_factor = 3
            h, w = cropped.shape[:2]
            cropped_upscaled = cv.resize(cropped, (w * scale_factor, h * scale_factor), interpolation=cv.INTER_CUBIC)
            
            # Recognize text
            raw_text = pytesseract.image_to_string(cropped_upscaled, config='--psm 7 --dpi 300').strip()
            
            # Filter out noise - only process valid text
            if is_valid_text(raw_text):
                smoothed_text = smooth_text_recognition(box_idx, raw_text)

                if smoothed_text:
                    # Print to console
                    print(f"✓ Detected: {smoothed_text}")
                    collected_text.append(smoothed_text)
                    
                    # Draw on frame
                    cv.putText(frame, smoothed_text, (int(vertices[1][0]), int(vertices[1][1])), 
                              cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Draw bounding box
            for j in range(4):
                p1 = (int(vertices[j][0]), int(vertices[j][1]))
                p2 = (int(vertices[(j + 1) % 4][0]), int(vertices[(j + 1) % 4][1]))
                cv.line(frame, p1, p2, (0, 255, 0), 2)

        # Display info
        info = f"Frame: {frame_count} | Texts collected: {len(set(collected_text))}"
        cv.putText(frame, info, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv.imshow(kWinName, frame)
        
        key = cv.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and args.mode == 'document':
            if collected_text:
                save_recognized_text(collected_text)
                collected_text = []
            else:
                print("No text collected yet")

    cap.release()
    cv.destroyAllWindows()
    
    # Save remaining text
    if collected_text:
        print(f"\n📄 Final text count: {len(set(collected_text))}")
        if args.mode == 'document':
            save_recognized_text(collected_text)

if __name__ == "__main__":
    main()
