# Emotion Recognition System

Real-time emotion recognition using OpenCV and TensorFlow.

## Model Download

Download the trained model here:

https://drive.google.com/file/d/1DsVyVDf9osAI8b0VRkh5o8lsJkoXysbU/view?usp=sharing

After downloading, place:

emotion_detector.keras

inside the project folder.

## Dataset

Dataset used for training:

Human Face Emotions Dataset

Source:
https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions

The dataset contains facial emotion images used to train the EfficientNetB4 emotion recognition model.

Emotions used:
- Angry
- Fear
- Happy
- Sad
- Surprise

- ## Training Information

The model was trained using EfficientNetB4 on the Human Face Emotions dataset.

Dataset Distribution Used During Training:
- Angry: 8119 images
- Fear: 7786 images
- Happy: 14752 images
- Sad: 10043 images
- Suprise: 6582 images

Training Accuracy:
- Around 80% validation accuracy achieved.

Input Image Size:
- 224 × 224 × 3

Frameworks Used:
- TensorFlow
- OpenCV
- NumPy
