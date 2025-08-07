# Leaf-Based Tree Recognition on Raspberry Pi

## Project Structure

- `dataset/`: Leaf images (oak, maple, etc)
- `models/`: Trained TFLite model
- `scripts/`: Code for image capture and inference

## Usage

1. Activate environment: `source leafenv/bin/activate`
2. Capture data: `python scripts/capture_images.py`
3. Train model (on PC or with Teachable Machine)
4. Copy `model.tflite` to `models/`
5. Classify: `python scripts/classify_leaf.py`

https://studio.edgeimpulse.com/public/760555/live
