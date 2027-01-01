
# Personalized Driver Drowsiness Detection

A computer vision and deep learning-based academic prototype designed to detect changes in individual eye-blink behaviour through personalized baseline analysis.

## Project Overview

Conventional drowsiness detection approaches often use fixed thresholds. This project investigates a personalized approach by establishing an individual baseline and monitoring deviations in eye-blink parameters through a webcam.

## Key Features

- Real-time webcam-based eye tracking
- Custom CNN-based eye-state classification experiments
- MediaPipe facial landmark detection
- Eye Aspect Ratio (EAR) calculation
- Multi-participant registration and consent
- Personalized eye calibration
- Individual baseline generation
- Statistical deviation analysis
- Recovery-aware decision logic
- Audible warning mechanism
- Monitoring session logs and system verification

## Eye-Blink Parameters

1. Blink Duration
2. Eye Closing Time
3. Eye Reopening Time
4. Closed-Eye Time
5. Long-Closure Count
6. Blink Rate
7. Blink Variability
8. PERCLOS

## Technologies Used

- Python
- TensorFlow and Keras
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Matplotlib
- SoundDevice
- Google Colab
- Visual Studio Code
- Git and GitHub


## System Architecture

```mermaid
flowchart TD
    A[Participant Registration and Consent] --> B[Personalized Eye Calibration]
    B --> C[Calibration Validation]
    C --> D[Baseline Recording]
    D --> E[Baseline Generation and Verification]

    F[Live Webcam] --> G[OpenCV Frame Acquisition]
    G --> H[MediaPipe Face Landmarks]
    H --> I[Eye Aspect Ratio Calculation]
    I --> J[Eight Eye-Blink Parameters]

    E --> K[Personalized Deviation Analysis]
    J --> K

    K --> L[Recovery-Aware Decision Engine]
    L --> M[Monitoring Status]
    L --> N[Audio Alert]
    L --> O[Session Logs]
```


## Methodology

1. Dataset inspection and preprocessing
2. Custom CNN and MobileNet model training and comparison
3. Webcam acquisition and eye landmark extraction
4. Eye-blink parameter calculation
5. Participant registration and individual calibration
6. Personalized baseline creation
7. Real-time deviation analysis
8. Alert generation and system validation

## Model Performance Analysis

Custom CNN and MobileNetV3 were trained and compared for
binary eye-state classification using the CEW dataset.

| Model | Classification Performance | Selection |
|---|---|---|
| Custom CNN | Higher observed accuracy | Selected |
| MobileNetV3 | Comparatively lower accuracy | Comparison model |

### Custom CNN Training and Validation

![CNN Training and Validation](assets/cnn_training.png)

The training and validation curves demonstrate the learning
performance of the Custom CNN. Epoch 9 was selected based
on the lowest validation loss.

These results represent eye-state classification performance,
not overall driver drowsiness detection accuracy.

## Repository Structure

- `src/` — Source code and development-stage scripts
- `models/` — Required local model files
- `baseline/` — Personalized participant baseline storage
- `logs/` — Monitoring session records
- `results/` — Generated analysis results
- `requirements.txt` — Python dependencies
- `.gitignore` — Files excluded from version control

Runtime data directories may be created locally when required. Participant data and model binaries are not included in the initial repository.

## Installation

Tested setup: Windows with Python 3.13.

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Verify dependencies:

    python -m pip check

## Required Model Files

Place the following files inside the local `models/` directory:

- `cew_custom_cnn_final.keras`
- `face_landmarker.task`

The MediaPipe Face Landmarker model is available through the official Google AI Edge documentation:

https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker

The project-specific CNN weights must be obtained with appropriate authorization from the project maintainers. They are not distributed in the initial repository.

## Running the Application

After obtaining the required model files, execute:

    python src/98_generalized_application_launcher.py

## Application Workflow

1. Register a participant and confirm consent.
2. Perform personalized eye calibration.
3. Validate calibration.
4. Record personalized baseline sessions.
5. Verify recording quality.
6. Generate and activate the personalized baseline.
7. Start real-time personalized monitoring.

## System Verification

The clean local project copy achieved:

| Verification | Result |
|---|---|
| Application self-check | 27/27 passed |
| Generalized system self-check | 12/12 passed |
| Dependency compatibility check | Passed |
| Participant registration | Passed |

These results describe software self-checks, not drowsiness-classification accuracy or real-world driving validation.

## Dataset Acknowledgement

The eye-state classification experiments used the Closed Eyes in the Wild (CEW) dataset.

Reference: F. Song, X. Tan, X. Liu and S. Chen, "Eyes Closeness Detection from Still Images with Multi-scale Histograms of Principal Oriented Gradients," Pattern Recognition, 2014.

## Limitations

- Performance may vary with lighting and camera quality.
- Individual calibration is required.
- Eye behaviour alone may not reliably establish physiological drowsiness.
- This is a stationary experimental prototype and is not validated for actual driving.

## Future Enhancements

- Wearable infrared eye-sensing hardware
- Microcontroller integration
- Expanded participant evaluation
- Improved alert reliability
- Further validation of personalized thresholds

## Academic Project

Department of Computer Science and Engineering (Data Science)

Jawaharlal Nehru New College of Engineering, Shivamogga

Academic Year: 2026–2027
