import cv2
import numpy as np
from keras.models import load_model
from PIL import Image
import os

model = load_model("model/gesture_model.h5")

class_labels = [chr(i) for i in range(65, 91)]  

lower_green = np.array([40, 40, 40])
upper_green = np.array([90, 255, 255])

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print(" Failed to open webcam.")
    exit()

ret, frame = cap.read()
if not ret:
    print(" Failed to grab initial frame.")
    exit()

canvas = np.zeros_like(frame)
points = []

print("Running... Draw using green object. Press SPACE to predict, R to reset, ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print(" Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_green, upper_green)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    center = None
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 1000:
            ((x, y), radius) = cv2.minEnclosingCircle(c)
            M = cv2.moments(c)
            if M["m00"] > 0:
                center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
                points.append(center)
                cv2.circle(frame, center, 5, (0, 255, 0), -1)


    for i in range(1, len(points)):
        if points[i - 1] is None or points[i] is None:
            continue
        cv2.line(canvas, points[i - 1], points[i], (255, 255, 255), 10)


    if canvas.shape != frame.shape:
        canvas = cv2.resize(canvas, (frame.shape[1], frame.shape[0]))

    combined = cv2.addWeighted(frame, 0.7, canvas, 0.3, 0)
    cv2.imshow("Draw", combined)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:  
        break
    elif key == ord('r'):
        canvas = np.zeros_like(frame)
        points = []
        print("Canvas reset.")
    elif key == 32:  
        if points:
            gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
            bbox = cv2.boundingRect(np.array(points))
            x, y, w, h = bbox
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (28, 28))
            roi = Image.fromarray(roi)
            roi = np.array(roi).astype('float32') / 255.0
            roi = roi.reshape(1, 28, 28, 1)

            prediction = model.predict(roi)
            confidence = np.max(prediction)
            predicted_index = np.argmax(prediction)

            if confidence > 0.7:
                predicted_class = class_labels[predicted_index]
                print(f"Predicted: {predicted_class} ({confidence:.2f})")
            else:
                print("Not confident. Try again.")


cap.release()
cv2.destroyAllWindows()


# import cv2
# import numpy as np
# from keras.models import load_model
# from PIL import Image
# import os

# # Load the trained EMNIST model
# model = load_model("model/improved_gesture_model.h5")

# # EMNIST Letters: class 0 = 'A', class 25 = 'Z'
# class_labels = [chr(i) for i in range(65, 91)]  # A-Z

# # Green color detection range (tweak if needed)
# lower_green = np.array([40, 40, 40])
# upper_green = np.array([90, 255, 255])

# cap = cv2.VideoCapture(1)
# if not cap.isOpened():
#     print("Failed to open webcam.")
#     exit()

# ret, frame = cap.read()
# if not ret:
#     print("Failed to grab initial frame.")
#     exit()

# canvas = np.zeros_like(frame)
# points = []

# print("Running... Draw using green object. Press SPACE to predict, R to reset, ESC to exit.")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Failed to grab frame.")
#         break

#     frame = cv2.flip(frame, 1)
#     hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#     mask = cv2.inRange(hsv, lower_green, upper_green)
#     contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     center = None
#     if contours:
#         c = max(contours, key=cv2.contourArea)
#         if cv2.contourArea(c) > 1000:
#             ((x, y), radius) = cv2.minEnclosingCircle(c)
#             M = cv2.moments(c)
#             if M["m00"] > 0:
#                 center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
#                 points.append(center)
#                 cv2.circle(frame, center, 5, (0, 255, 0), -1)

#     for i in range(1, len(points)):
#         if points[i - 1] is None or points[i] is None:
#             continue
#         cv2.line(canvas, points[i - 1], points[i], (255, 255, 255), 10)

#     if canvas.shape != frame.shape:
#         canvas = cv2.resize(canvas, (frame.shape[1], frame.shape[0]))

#     combined = cv2.addWeighted(frame, 0.7, canvas, 0.3, 0)
#     cv2.imshow("Draw", combined)

#     key = cv2.waitKey(1) & 0xFF

#     if key == 27:  # ESC to exit
#         break
#     elif key == ord('r'):  # Reset canvas
#         canvas = np.zeros_like(frame)
#         points = []
#         print("Canvas reset.")
#     elif key == 32:  # SPACE pressed - do prediction
#         if points:
#             gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
#             bbox = cv2.boundingRect(np.array(points))

#             # Add padding to bounding box
#             padding = 10
#             x, y, w, h = bbox
#             x = max(0, x - padding)
#             y = max(0, y - padding)
#             w = min(gray.shape[1] - x, w + 2 * padding)
#             h = min(gray.shape[0] - y, h + 2 * padding)

#             roi = gray[y:y+h, x:x+w]

#             # Threshold for clarity
#             _, roi = cv2.threshold(roi, 50, 255, cv2.THRESH_BINARY)

#             # Resize to match model input
#             roi = cv2.resize(roi, (28, 28))
#             roi = Image.fromarray(roi)
#             roi = np.array(roi).astype('float32') / 255.0
#             roi = roi.reshape(1, 28, 28, 1)

#             # Predict
#             prediction = model.predict(roi)
#             confidence = np.max(prediction)
#             predicted_index = np.argmax(prediction)

#             if confidence > 0.7:
#                 predicted_class = class_labels[predicted_index]
#                 print(f"Predicted: {predicted_class} ({confidence:.2f})")
#             else:
#                 print("Not confident. Try again.")

# cap.release()
# cv2.destroyAllWindows()
