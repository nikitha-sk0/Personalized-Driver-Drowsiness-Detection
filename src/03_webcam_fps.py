import cv2
import time

window_name = "Webcam FPS Test"

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Unable to access webcam.")
    cap.release()
    exit()

frame_count = 0
total_frames = 0
fps = 0

start_time = time.perf_counter()
fps_start_time = start_time

print("Webcam FPS measurement started.")
print("Press Q or ESC to exit.")

cv2.namedWindow(window_name)

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Error: Unable to capture frame.")
            break

        current_time = time.perf_counter()

        frame_count += 1
        total_frames += 1

        elapsed_time = current_time - start_time
        fps_elapsed = current_time - fps_start_time

        # Calculate FPS every second
        if fps_elapsed >= 1.0:
            fps = frame_count / fps_elapsed
            frame_count = 0
            fps_start_time = current_time

        # Display FPS
        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display elapsed time
        cv2.putText(
            frame,
            f"Time: {elapsed_time:.2f} sec",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Display total frames
        cv2.putText(
            frame,
            f"Frames: {total_frames}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break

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

    total_time = time.perf_counter() - start_time

    average_fps = (
        total_frames / total_time
        if total_time > 0 else 0
    )

    cap.release()
    cv2.destroyAllWindows()

    print("\n--- Webcam Performance Summary ---")
    print(f"Total frames: {total_frames}")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Average FPS: {average_fps:.2f}")
    print("Webcam closed successfully!")

#python src/03_webcam_fps.py