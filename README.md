# rPPG Heart Rate Monitor

This is a real-time remote Photoplethysmography (rPPG) heart rate monitor built with FastAPI, OpenCV, and MediaPipe. It extracts a physiological heart rate signal purely from a webcam feed by analyzing micro-color changes in the user's skin.

## Key Features
- **Dynamic Face Tracking:** Uses precise MediaPipe facial landmarks (Forehead and Lower Cheeks) to securely anchor Region of Interest (ROI) bounding boxes, even when the user moves or wears glasses.
- **POS Algorithm:** Uses the Plane-Orthogonal-to-Skin (POS) algorithm for robust RGB fusion, rejecting specular glares and motion artifacts.
- **Bandpass Filtering & FFT:** Applies a 3rd-order Butterworth bandpass filter (0.7 - 4.0 Hz) and Super-Resolution Zero-Padded FFT to identify the dominant physiological frequency.
- **Signal Stabilization:** Calculates a 7-frame rolling average for smartwatch-level UI stability, dynamically discarding readings with poor Signal-to-Noise Ratio (SNR).
- **Dynamic Framerate:** Actively monitors real-time webcam processing FPS to prevent BPM drift during CPU load spikes.

---

## How to Run (Option 1: Docker Compose) **(Recommended)**

To ensure zero Python environment or dependency conflicts, you can completely containerize the application using Docker.

Because the Python backend requires direct hardware access to your webcam (device 0), we use Docker Compose to securely mount your local camera into the container.

1. Ensure you have Docker Desktop installed and running.
2. In the root of this project, simply run:
```bash
docker-compose up --build
```
3. Once the server says `Application startup complete`, open your browser to:
   **http://localhost:8000**

*(Note for Mac/Windows Users: Depending on your Docker Desktop privacy settings, Docker may prompt you for permission to access your camera).*

---

## How to Run (Option 2: Local Python Environment)

If you prefer to run the application directly on your host machine to guarantee raw native webcam access:

1. Create and activate a fresh virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

2. Install the required dependencies:
```bash
pip install -r rppg_app/requirements.txt
```

3. Start the Uvicorn web server:
```bash
python -m uvicorn rppg_app.backend.main:app --host 0.0.0.0 --port 8000
```
4. Open your browser to: **http://localhost:8000**

---

## Usage Instructions
1. Ensure you are in a **well-lit room**, with the primary light source lighting your face (avoid strong backlighting).
2. Sit roughly 1-2 feet from the camera so the UI brackets clearly frame your forehead and lower cheeks.
3. Keep your head relatively still. The algorithm compensates for micro-movements, but heavy talking or shaking will destroy the physiological signal.
4. Wait approximately **5 to 10 seconds** for the initialization buffer to fill and calculate the first stable heart rate reading.
