import cv2

window_name = "Drowsiness Detection - Webcam"

# Open the default laptop camera
cap = cv2.VideoCapture(0)

# Check camera availability
if not cap.isOpened():
    print("Error: Unable to access webcam.")
    cap.release()
    exit()

print("Webcam opened successfully!")
print("Press Q or ESC to close the webcam.")

cv2.namedWindow(window_name)

try:
    while True:

        # Capture a video frame
        ret, frame = cap.read()

        if not ret:
            print("Error: Unable to capture frame.")
            break

        # Display the live video
        cv2.imshow(window_name, frame)

        # Check keyboard input
        key = cv2.waitKey(1) & 0xFF

        # Close using q, Q or ESC
        if key in (ord('q'), ord('Q'), 27):
            break

        # Check whether the window was closed
        try:
            if cv2.getWindowProperty(
                window_name, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

        except cv2.error:
            break

except KeyboardInterrupt:
    print("\nProgram stopped manually.")

finally:

    # Release camera resources
    cap.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()

    print("Webcam closed successfully!")