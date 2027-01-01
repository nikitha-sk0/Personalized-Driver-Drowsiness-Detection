import sys
import time
import winsound


def main():

    print("=" * 60)
    print("AUDIO COMPATIBILITY TEST")
    print("=" * 60)

    print(f"Operating system: {sys.platform}")
    print("Audio module: winsound")

    frequency = 1000
    duration = 500

    print(f"Frequency: {frequency} Hz")
    print(f"Duration: {duration} milliseconds")

    print("\nStarting audio test...")

    try:

        for beep_number in range(1, 4):

            print(f"Playing beep {beep_number}/3")

            winsound.Beep(frequency, duration)

            time.sleep(0.5)

        print("\n[PASS] All audio calls completed.")
        print("Audio compatibility test completed.")
        print("Manual sound confirmation required.")

    except Exception as error:

        print(f"\n[FAIL] Audio test failed: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()

#python -m py_compile src/46_audio_compatibility.py
#python src/46_audio_compatibility.py