# Forest Fire Detection

End-to-end forest fire detection system. MobileNetV2 is fine-tuned with transfer learning on forest images to classify **fire vs no-fire**. The decision threshold favours **recall**, because a missed fire costs far more than a false alarm. The model is served as a **Streamlit app in Docker** that analyses images and video frames.

![App screenshot](app_screenshot.png)

## Results

Evaluated on the dataset's official Testing set (380 images the model never saw in training or threshold tuning):

| Metric | Value |
|---|---|
| Accuracy | 99.2% |
| Recall (fire) | 99.5% |
| Precision (fire) | 99.0% |
| ROC-AUC | 0.9998 |
| Missed fires | 1 of 190 |
| False alarms | 2 of 190 |

Confusion matrix (official Testing set): TN 188, FP 2, FN 1, TP 189.

## Pipeline

1. **Data**: folders train/val/test, loaded with `image_dataset_from_directory`, resized to 224x224.
2. **Augmentation**: flip, rotation, zoom, contrast.
3. **Backbone**: MobileNetV2 pretrained on ImageNet.
4. **Head**: GlobalAveragePooling, Dropout, Dense(1, sigmoid) = P(fire).
5. **Phase 1**: backbone frozen, head trained at lr 1e-3.
6. **Phase 2**: last 30 backbone layers unfrozen, lr 1e-5.
7. **Callbacks**: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau.
8. **Evaluation**: precision, recall, F1, ROC-AUC and confusion matrix on untouched test sets.
9. **Serving**: Streamlit app (image and video, every N-th frame), Dockerised.

## Threshold

The app's default decision threshold is 0.3 (adjustable with a slider). It is lower than the usual 0.5 on purpose, to favour recall: extra false alarms are cheaper than a missed fire. A first attempt with a threshold of 0.92 missed 12 of 190 fires even though ROC-AUC was 0.9998, which shows that the threshold, not just the model, decides which errors you make.

## Run

```bash
python prepare_data.py "Forest Fire Dataset"
python train.py --data data
python evaluate.py
streamlit run app.py
```

Docker:

```bash
docker build -t fire-detector .
docker run -p 8501:8501 fire-detector
```

Then open http://localhost:8501.

## Limitations

- Image-level classifier only: it does not show where the fire is.
- Sunsets, fog and red-toned scenes are likely false-alarm sources.
- Video is analysed frame by frame, with no temporal smoothing.
- The dataset is small and clean, so real-world performance will likely be lower.
