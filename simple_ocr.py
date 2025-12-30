#!/usr/bin/env python3
"""
Simple Page OCR - Uses Tesseract directly without EAST detection
Better for scanning documents with continuous text
Shows bounding boxes for detected text regions
"""

import cv2 as cv
import pytesseract
from pytesseract import Output
from datetime import datetime
import argparse

def draw_text_boxes(image, data):
    """Draw bounding boxes around detected text"""
    # Get data with word-level information
    data = pytesseract.image_to_data(image, config='--psm 6 --oem 1 -l eng', output_type=Output.DICT)
    
    h, w = image.shape[:2]
    
    # Draw bounding boxes for words with reasonable confidence
    for i in range(len(data['text'])):
        if int(data['conf'][i]) > 30:  # Only draw boxes for text with >30% confidence
            x, y, width, height = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            if width > 0 and height > 0:  # Valid bounding box
                cv.rectangle(image, (x, y), (x + width, y + height), (0, 255, 0), 2)
                # Draw text above the box
                cv.putText(image, data['text'][i], (x, y - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    return image

def main():
    parser = argparse.ArgumentParser(description="Simple Document OCR using Tesseract with Bounding Boxes")
    parser.add_argument('--input', help='Path to image file. Skip to use camera.')
    args = parser.parse_args()
    
    kWinName = "Document OCR - Press 's' to scan, 'q' to quit"
    cv.namedWindow(kWinName, cv.WINDOW_NORMAL)
    
    cap = cv.VideoCapture(args.input if args.input else 0)
    
    print("\n📄 Simple Document OCR Mode with Bounding Boxes")
    print("💡 Hold document still and press 's' to scan\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        cv.imshow(kWinName, frame)
        
        key = cv.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            print("🔍 Scanning document...")
            
            # Save the captured frame for debugging
            cv.imwrite("captured_frame.jpg", frame)
            print("📸 Saved captured frame as captured_frame.jpg")
            
            # Upscale for better Tesseract accuracy
            scale = 2
            h, w = frame.shape[:2]
            upscaled = cv.resize(frame, (w * scale, h * scale), interpolation=cv.INTER_CUBIC)
            
            # Apply preprocessing - try adaptive threshold for better results
            gray = cv.cvtColor(upscaled, cv.COLOR_BGR2GRAY)
            binary = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2)
            
            # Full page OCR with better config for documents
            text = pytesseract.image_to_string(binary, config='--psm 6 --oem 1 -l eng')
            
            # Draw bounding boxes on a copy of the original upscaled frame
            display_frame = upscaled.copy()
            display_frame = draw_text_boxes(display_frame, binary)
            
            # Show result with bounding boxes
            cv.imshow(kWinName, display_frame)
            
            print("\n" + "="*60)
            print("EXTRACTED TEXT:")
            print("="*60)
            print(text)
            print("="*60 + "\n")
            
            # Save to file
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open("ocr_results.txt", "a") as f:
                f.write(f"\n--- Scan: {timestamp} ---\n")
                f.write(text)
                f.write("\n")
            
            print("✓ Saved to ocr_results.txt")
            print("Press any key to continue...\n")
            cv.waitKey(0)
    
    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
