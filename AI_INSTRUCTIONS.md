# Project Real-Time Digital Human - AI Agent Master Guidelines

## 1. Project Background (Context for AI)
You are now working on a **Real-Time Digital Human (Lip-Sync/Video Generation) System**. 
This repository (`ubuntu_workspace/`) is a clean workspace containing the extracted **pure Python core algorithms** (DINet, WeNet, SCRFD) and their pre-trained weights, stripped from an old, closed-source Windows compiled application (`legacy_windows/` - **DO NOT USE THIS FOLDER**).

Your overarching goal is to transform this disconnected collection of deep-learning algorithms into a **Real-Time Streaming Digital Human Backend Server** capable of running on **Ubuntu with an NVIDIA RTX 5090 GPU**.

## 2. Directory Structure & Invariants
- `ubuntu_workspace/core/`: Contains the PyTorch source code for the inference modules.
  - `landmark2face_wy/`: DINet implementation (Face Generation).
  - `wenet/`: WeNet implementation (Audio Feature/PPG Extraction).
  - `face_detect_utils/`: SCRFD & 3DMM (Face Detection and Alignment).
- `ubuntu_workspace/weights/`: Pre-trained `.pth`, `.pt`, and `.onnx` model models.
- `ubuntu_workspace/api/`: **(Your Work Area)** Where you should implement the FastAPI and WebRTC (`aiortc`) streaming server.
- `ubuntu_workspace/utils/`: Helper scripts from the original system.

## 3. The Objective: Conversational Real-Time WebRTC Implementation
The final product must be a **FastAPI + aiortc** server incorporating the **LiveTalking** communication pipeline:
1. **Frontend**: Sends microphone AudioTrack via WebRTC.
2. **Backend Brain (LiveTalking Conversational Flow)**:
   - Recieves Audio Buffer -> Processes via **ASR** (Tencent / FunASR / LipASR).
   - Passes Text to **LLM** (e.g. standard OpenAI endpoint / Doubao).
   - Generates response -> passes Streaming Text to **TTS** (e.g. Doubao TTS / Edge TTS / Tencent).
3. **Backend Graphics (DINet Core Execution)**: 
   - Receives the newly generated PCM Audio from the TTS component.
   - Extracts features using WeNet (Streaming approach: sliding window / chunking).
   - Generates the driven face frame using DINet (utilizing pre-calculated face alignment).
   - Blends the face back into the background frame.
   - Sends both the TTS Audio and the Genereated Frame back via WebRTC Audio/Video Tracks.

## 4. Behavioral Guidelines for AI Development

### [Rule 1: Never Touch the Legacy Code for Execution]
Do not attempt to execute or reverse-engineer any `.pyd` files or `app.py/开始.bat` in the `legacy_windows` directory. It is completely obsolete. Build everything from scratch using the Python modules in `ubuntu_workspace/core/`.

### [Rule 2: Focus on Streaming & Concurrency]
The original code in `core/` was designed for offline batch processing (e.g., reading a whole `.wav` and `.mp4`, processing them, and saving a new `.mp4`). 
**Your most critical task** is modifying these scripts so they accept **in-memory chunks** (e.g., 40ms~200ms audio segments and single RGB numpy frames) and return data instantly without saving to disk.

### [Rule 3: Performance First (RTX 5090)]
You are developing for a machine with an NVIDIA RTX 5090.
- Explicitly enforce `device='cuda'` across all PyTorch instances.
- Migrate PyTorch models to FP16 (`model.half()`) or apply `torch.cuda.amp.autocast`.
- Consider `TensorRT` optimization paths for the PyTorch/ONNX models if framerates are insufficient.
- Eliminate all unneeded CPU-GPU tensor copies in the main rendering loop.

### [Rule 4: Write Clean, Modular Code]
When creating the WebRTC bridging logic (e.g., `server.py` and `rtc_handler.py`), keep the networking code strictly separated from the Deep Learning execution logic.

---

### -> Implementation Step 1 (Action Item for the Next AI Prompt):
**"Build an offline standalone Python script inside `ubuntu_workspace/` that imports `wenet` and `DINet`, feeds them a hardcoded dummy audio chunk and face image, and proves that a single frame can be pushed through the pipeline successfully on Ubuntu without crashing."**
