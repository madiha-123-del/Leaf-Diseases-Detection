from keras.models import load_model
import cv2
import numpy as np
import time

# Disable scientific notation
np.set_printoptions(suppress=True)

print("=== Keras Model Prediction System ===")

# Load model and labels
try:
    model = load_model("keras_model.h5", compile=False)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Model loading failed: {e}")
    exit()

try:
    with open("labels.txt", "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    print("✓ Labels loaded successfully")
except Exception as e:
    print(f"✗ Labels loading failed: {e}")
    exit()

# Camera setup with multiple backend attempts
print("\n=== Camera Setup ===")

# Try different camera backends and indices
camera_backends = [
    (cv2.CAP_MSMF, "MSMF"),
    (cv2.CAP_DSHOW, "DirectShow"),
    (cv2.CAP_ANY, "Default")
]

camera = None
for backend, name in camera_backends:
    for index in [0, 1, 2]:
        print(f"Trying camera {index} with {name} backend...")
        camera = cv2.VideoCapture(index, backend)
        
        if camera.isOpened():
            # Test if we can actually read frames
            ret, test_frame = camera.read()
            if ret and test_frame is not None:
                print(f"✓ Camera {index} ({name}) working!")
                break
            else:
                camera.release()
                camera = None
        else:
            camera.release()
            camera = None
    
    if camera and camera.isOpened():
        break

if not camera or not camera.isOpened():
    print("✗ No working camera found")
    print("\nTroubleshooting steps:")
    print("1. Check if camera is connected")
    print("2. Close other apps using the camera")
    print("3. Check Windows Camera Privacy Settings")
    print("4. Try running as administrator")
    exit()

# Configure camera
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)

print("\n=== Starting Prediction ===")
print("Press ESC to exit")

# Warm up camera
for i in range(5):
    camera.read()

while True:
    ret, frame = camera.read()
    
    if not ret or frame is None:
        print("⚠ Failed to read frame, retrying...")
        time.sleep(0.1)
        continue
    
    # Display frame
    display_frame = frame.copy()
    
    try:
        # Process frame
        processed = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        input_array = np.asarray(processed, dtype=np.float32).reshape(1, 224, 224, 3)
        input_array = (input_array / 127.5) - 1
        
        # Predict
        prediction = model.predict(input_array, verbose=0)
        index = np.argmax(prediction)
        confidence = prediction[0][index]
        
        # Display results
        class_name = class_names[index] if index < len(class_names) else f"Class_{index}"
        if len(class_name) > 2:
            class_name = class_name[2:]
            
        text = f"{class_name}: {confidence*100:.1f}%"
        cv2.putText(display_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Keras Model Prediction", display_frame)
        
    except Exception as e:
        print(f"Processing error: {e}")
        continue
    
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

camera.release()
cv2.destroyAllWindows()
print("✓ Application closed")
