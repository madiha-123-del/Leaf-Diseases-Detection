from keras.models import load_model  # TensorFlow is required for Keras to work
import cv2  # Install opencv-python
import numpy as np

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

print("Starting Keras Model Prediction System...")

# Load the model
try:
    model = load_model("keras_model.h5", compile=False)
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit()

# Load the labels
try:
    with open("labels.txt", "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    print("✓ Labels loaded successfully!")
    print(f"Found {len(class_names)} classes: {class_names}")
except Exception as e:
    print(f"✗ Error loading labels: {e}")
    exit()

# Try different camera indices
camera = None
for camera_index in [0, 1, 2]:
    print(f"Trying camera index {camera_index}...")
    camera = cv2.VideoCapture(camera_index)
    if camera.isOpened():
        print(f"✓ Camera {camera_index} opened successfully!")
        break
    camera.release()

if not camera or not camera.isOpened():
    print("✗ Error: Could not open any camera")
    print("Please check:")
    print("1. Your webcam is connected")
    print("2. No other application is using the camera")
    print("3. Camera permissions are granted")
    exit()

# Set camera properties
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)

print("Press ESC to exit")
print("-" * 50)

frame_count = 0
while True:
    ret, frame = camera.read()
    
    if not ret or frame is None:
        frame_count += 1
        if frame_count > 5:
            print("✗ Too many failed frames, exiting...")
            break
        continue
    
    frame_count = 0
    
    # Create display copy
    display_frame = frame.copy()
    
    try:
        # Resize for model input
        input_image = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        
        # Prepare for prediction
        input_array = np.asarray(input_image, dtype=np.float32).reshape(1, 224, 224, 3)
        input_array = (input_array / 127.5) - 1
        
        # Predict
        prediction = model.predict(input_array, verbose=0)
        index = np.argmax(prediction)
        confidence = prediction[0][index]
        
        # Get class name
        if index < len(class_names):
            class_name = class_names[index]
            if len(class_name) > 2:
                class_name = class_name[2:]
        else:
            class_name = f"Class_{index}"
        
        # Display results
        text = f"{class_name}: {confidence*100:.1f}%"
        cv2.putText(display_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        print(f"Class: {class_name} | Confidence: {confidence*100:.1f}%")
        
    except Exception as e:
        print(f"✗ Error during processing: {e}")
    
    cv2.imshow("Keras Model Prediction", display_frame)
    
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

camera.release()
cv2.destroyAllWindows()
print("✓ Application closed successfully")
