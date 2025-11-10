# live_web_app.py

import gradio as gr
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import sys

# --- 1. Configuration for Freshness Model (Model B) ---
FRESHNESS_MODEL_PATH = 'food_freshness_model.keras'
IMG_WIDTH = 150
IMG_HEIGHT = 150
# Make sure this matches your training output!
CLASS_MAP = {'fresh': 0, 'rotten': 1} 
CLASS_NAMES = {v: k for k, v in CLASS_MAP.items()}

# --- 2. Food List for YOLO Model (Model A) ---
KNOWN_FOOD_CLASSES = {
    'apple', 'banana', 'orange', 'broccoli', 'carrot'
}

# --- 3. Colors (B, G, R) ---
COLOR_FRESH = (0, 255, 0)  # Green
COLOR_ROTTEN = (0, 0, 255) # Red

# --- 4. Load All Models (Global) ---
# We load the models *once* when the script starts.
print("Loading all models, please wait...")
try:
    # Load YOLOv8-Large model
    detection_model = YOLO('yolov8l.pt') 
    # Load your trained freshness model
    freshness_model = tf.keras.models.load_model(FRESHNESS_MODEL_PATH)
    print("All models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    sys.exit()

def predict_freshness(image_array):
    """
    Predicts the freshness of a single image array (the cropped object).
    This function is optimized for speed.
    """
    try:
        img_resized = cv2.resize(image_array, (IMG_WIDTH, IMG_HEIGHT))
        img_rescaled = img_resized / 255.0
        img_batch = np.expand_dims(img_rescaled, axis=0)
        prediction = freshness_model.predict(img_batch, verbose=0) 
        score = prediction[0][0]

        if score > 0.5:
            return "ROTTEN", score
        else:
            return "FRESH", (1 - score)
    except Exception:
        return "ERROR", 0

def analyze_video_frame(frame):
    """
    This is the main function that Gradio will call for each frame.
    It takes one frame and returns one annotated frame.
    """
    if frame is None:
        return None
    frame=frame.copy()

    # --- 5. Run Detection ---
    results = detection_model(frame, verbose=False) 
    
    # Loop through all detected objects in this frame
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            class_name = detection_model.names[cls_id]
            
            # --- 6. Check if it's food ---
            if class_name in KNOWN_FOOD_CLASSES:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                if x2 > x1 and y2 > y1:
                    crop_img = frame[y1:y2, x1:x2]
                    status, conf = predict_freshness(crop_img)
                    
                    color = COLOR_FRESH if status == "FRESH" else COLOR_ROTTEN
                    label = f"{class_name}: {status} ({conf*100:.0f}%)"
                    
                    # Draw the box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Return the modified frame
    return frame

# --- 7. Create and Launch the Gradio Web App ---
print("Launching Gradio web app...")

# 'gr.Image(sources=["webcam"]' creates the webcam component
# 'gr.Image()' creates the output video component
# 'streaming=True' and 'live=True' make it run in real-time
app = gr.Interface(
    fn=analyze_video_frame,
    inputs=gr.Image(sources=["webcam"], streaming=True),
    outputs=gr.Image(),
    live=True,
    title="Real-Time Food Freshness Scanner",
    description="Hold a fruit or vegetable up to the camera to check its freshness. (Model knows: apple, banana, orange, broccoli, carrot)"
)

# launch() starts the local web server
app.launch() 

print("Gradio app is running. Open the URL in your browser.")