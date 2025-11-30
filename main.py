import cv2
from deepface import DeepFace
import numpy as np # Needed for creating a dummy image
import time        # Needed for FPS calculation

# --- Model Pre-loading ---
print("Loading DeepFace models... This may take a moment.")
try:
    # Create a simple dummy image (black 100x100) for pre-loading
    dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
    _ = DeepFace.analyze(
        dummy_image,
        actions=['emotion'],
        enforce_detection=False,      # Set to False to prevent errors during dummy analysis
        detector_backend='mediapipe', # Changed for better real-time performance on CPU
        silent=True                   # Suppress output for the dummy analysis
    )
    print("DeepFace models loaded successfully.")
except Exception as e:
    print(f"Error loading DeepFace models: {e}")
    print("Please ensure you have an internet connection for initial model downloads.")
    exit()

# --- Define colors for each emotion ---
# Colors are in BGR format (Blue, Green, Red)
emotion_colors = {
    "happy": (0, 255, 255),    # yellow
    "sad": (255, 0, 0),      # Blue
    "angry": (0, 0, 255),    # Red
    "neutral": (255, 0, 225),# magenta
    "surprise": (0, 255, 0), # green
    "disgust": (255, 255, 0),  # cayan
    "fear": (0, 165, 255),   # Orange (approx)
    "default": (128, 128, 128) # Grey for 'Detecting...' or unknown
}


# --- Initialize camera ---
cap = cv2.VideoCapture(0) # 0 for default webcam

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

# Try to set camera resolution for efficiency (optional, camera may not support)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
# cap.set(cv2.CAP_PROP_FPS, 30) # Attempt to set FPS (camera might not honor it)


print("Starting video stream. Press 'q' to quit or close the window.")

# Variables for FPS calculation
prev_frame_time = 0
new_frame_time = 0
font = cv2.FONT_HERSHEY_SIMPLEX

# Variables for frame skipping
frame_skip = 3 # Analyze every 3rd frame (adjust this: 1 for every frame, 2 for every other, etc.)
frame_count = 0
current_results = [] # Stores results from the last analyzed frame

try:
    # --- Main video processing loop ---
    while True:
        ret, frame = cap.read() # Read a frame from the camera
        if not ret:
            print("Error: Failed to grab frame.")
            break # Breaks out of the while loop if frame not read

        # Create a copy of the frame to draw on, leaving the original for potential re-analysis or other uses
        display_frame = frame.copy()

        # --- DeepFace analysis (only runs every 'frame_skip' frames) ---
        if frame_count % frame_skip == 0:
            try:
                results = DeepFace.analyze(
                    frame,                          # Analyze the current frame
                    actions=['emotion'],
                    enforce_detection=False,        # Set to False to prevent ValueError if no face is found
                    detector_backend='opencv'    # Use the pre-loaded backend
                )
                current_results = results # Store the fresh results for subsequent frames
            except Exception as e:
                print(f"An error occurred during DeepFace analysis for this frame: {e}")
                current_results = [] # Clear results to avoid drawing old data on error
                pass
        else:
            # Use the results from the last analyzed frame for consistency
            results = current_results

        # --- Drawing logic: Use DeepFace's results for rectangles and text ---
        if isinstance(results, list) and len(results) > 0:
            for face_result in results:
                # Get the region of the detected face from DeepFace's results
                x, y, w, h = face_result['region']['x'], face_result['region']['y'], face_result['region']['w'], face_result['region']['h']

                # Initialize text_color to default for faces where emotion is not yet determined
                text_color = emotion_colors["default"] 

                # Check if emotion data is available for this face
                if 'emotion' in face_result and face_result['emotion']:
                    dominant_emotion = max(face_result['emotion'], key=face_result['emotion'].get)
                    
                    # Get color based on dominant emotion, default to grey if not found
                    text_color = emotion_colors.get(dominant_emotion, emotion_colors["default"])

                    # Draw a rectangle around the detected face with emotion-based color
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), text_color, 2) 

                    # Put text above the rectangle, showing the dominant emotion
                    cv2.putText(display_frame, dominant_emotion,
                                (x, y - 10),            # Position: 10 pixels above the top-left of the face
                                font, 0.9,              # Font, scale
                                text_color,             # Color: Dynamically set based on emotion
                                2,                      # Thickness
                                cv2.LINE_AA)            # Anti-aliased text for smoother appearance
                else:
                    # If no emotion is detected for a face, show 'Detecting...' in default color and draw a grey rectangle
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), text_color, 2) # Grey rectangle
                    cv2.putText(display_frame, "Detecting...",
                                (x, y - 10),
                                font, 0.7,
                                text_color, # Grey color for 'Detecting...'
                                1,
                                cv2.LINE_AA)

        # --- FPS Calculation and Display ---
        new_frame_time = time.time()
        # Avoid division by zero if time difference is extremely small
        if (new_frame_time - prev_frame_time) > 0:
            fps = 1 / (new_frame_time - prev_frame_time)
        else:
            fps = 0 # Or handle as appropriate
        prev_frame_time = new_frame_time
        fps_text = f"FPS: {int(fps)}"

        # Put FPS text on the top-left of the display frame
        cv2.putText(display_frame, fps_text,
                    (10, 30),               # Position
                    font, 1,                # Font, scale
                    (255, 0, 0),          # Color: blue (BGR)
                    2,                      # Thickness
                    cv2.LINE_AA)            # Anti-aliased text

        # Display the processed frame
        cv2.imshow('Live Emotion Detection', display_frame)

        # --- Adjust this value to control display speed ---
        # A value of 1 means ~max FPS.
        # For ~30 FPS, use 33 (1000ms / 30fps).
        # For ~15 FPS, use 66 (1000ms / 15fps).
        # Experiment to find what looks best for your system.
        wait_key_delay = 100 # Increased delay for slower frame rate and better 'q' responsiveness
        if cv2.waitKey(wait_key_delay) & 0xFF == ord('q'):
            print("Quitting by 'q' key press.")
            break # Breaks out of the while loop

        frame_count += 1 # Increment frame count for frame skipping logic

# --- This 'finally' block *always* executes to ensure resources are released ---
finally:
    print("Releasing camera and destroying windows...")
    cap.release()
    cv2.destroyAllWindows()
    print("Resources released.")
