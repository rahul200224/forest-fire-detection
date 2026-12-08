# Interview Guide: Forest Fire Detection

## 30-second pitch (memorise this)
"I built an end-to-end forest fire detection system. I fine-tuned MobileNetV2 with transfer
learning on forest images to classify fire vs no-fire, tuned the decision threshold to favour
recall because missing a fire is costlier than a false alarm, and deployed it as a Streamlit app
in Docker that analyses images and video frames."

## How the pipeline works (know every step)
1. **Data**: folders train/val/test -> `image_dataset_from_directory`, resized to 224x224.
2. **Augmentation**: flip, rotate, zoom, contrast -> model sees more variety, overfits less.
3. **Backbone**: MobileNetV2 pretrained on ImageNet (already knows edges, textures, colours).
4. **Head**: GlobalAveragePooling -> Dropout -> Dense(1, sigmoid) = probability of fire.
5. **Phase 1**: backbone frozen, train head only (lr 1e-3).
6. **Phase 2**: unfreeze last 30 layers, fine-tune (lr 1e-5) so features adapt to fire/smoke.
7. **Callbacks**: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau on validation AUC/loss.
8. **Evaluation**: precision, recall, F1, ROC-AUC, confusion matrix on an untouched test set.
9. **Serving**: Streamlit app (image + video, sampling every N-th frame), Dockerised.

## Likely interview questions and answers

**Why transfer learning instead of training a CNN from scratch?**
Small dataset, limited compute. A pretrained network already has general visual features, so
it converges faster and generalises better.

**Why MobileNetV2?**
Light (~14 MB), fast on CPU, good accuracy. Suits real-time use and edge devices such as drones or
watchtower cameras. ResNet/EfficientNet are alternatives.

**Why freeze first, then fine-tune?**
A new random head produces large gradients that would wreck good pretrained weights. Train the head
first, then unfreeze the top layers with a very small learning rate.

**Why sigmoid + binary cross-entropy?**
Two classes, one output giving P(fire). Softmax with 2 neurons is equivalent.

**Which metric matters most?**
Recall on the fire class: a missed fire is far more expensive than a false alarm. I also look at
precision (alarm fatigue), F1, ROC-AUC. Accuracy alone can mislead with imbalanced data.

**What is the threshold and why change it?**
Default is 0.5. Lowering it to ~0.3 increases recall and reduces precision. I expose it as a slider.

**How did you handle overfitting?**
Augmentation, dropout, early stopping, transfer learning with frozen layers, validation monitoring.

**How would you handle class imbalance?**
Class weights in `model.fit`, oversampling fire images, focal loss, and using PR-AUC/recall.

**What is data leakage and how did you avoid it?**
Near-identical images in train and test inflate scores. I split by source/video, not by random frame.

**Smoke vs fire, sunsets, red-coloured objects: false positives?**
Add hard negatives (sunsets, red foliage, fog, sun glare) to the no_fire class, then retrain.
Collect misclassified images from the app and add them back (active learning loop).

**Classification vs detection vs segmentation?**
Mine is classification (is there fire in the image?). Detection (YOLOv8) draws boxes and gives
location; segmentation gives per-pixel fire area. Next step: YOLOv8 for localisation.

**Why did you put preprocessing inside the model?**
Training and serving can't drift apart; the app just feeds raw RGB pixels.

**What is BatchNorm and why `training=False` on the base model?**
BatchNorm uses running statistics at inference. When fine-tuning with a small batch/lr, keeping it in
inference mode avoids destroying those statistics.

**What are Precision, Recall, F1, ROC-AUC?**
Precision = TP/(TP+FP). Recall = TP/(TP+FN). F1 = harmonic mean. ROC-AUC = ability to rank fire above
no-fire across all thresholds.

**How would you deploy at scale?**
Export to TensorFlow Lite / ONNX, serve behind FastAPI, containerise, run on Kubernetes or a serverless
GPU, add monitoring for data drift and a feedback loop.

**How would you make it real-time?**
Sample frames, batch inference, quantise the model (INT8 TFLite), temporal smoothing (alarm only if
3 of last 5 frames are fire) to cut flicker.

**What would you improve?**
More diverse data (night, smoke, different forests), YOLO for localisation, Grad-CAM for
explainability, alert system (SMS/email/Telegram), satellite/thermal data, CI/CD.

**What is the biggest challenge you faced?**
Say honestly: false positives on sunsets/orange scenes, fixed with hard negatives and threshold tuning.
(Only claim this if it is true for your run. Run the project and note your real challenge.)

## Resume

**Project title:** Forest Fire Detection System | Python, TensorFlow/Keras, OpenCV, Streamlit, Docker

Bullets (replace X with YOUR real results from `python -m src.evaluate`):
* Built an end-to-end forest fire detection system by fine-tuning MobileNetV2 (transfer learning) on N forest images, achieving X% recall and X% F1 on a held-out test set.
* Applied data augmentation, dropout and early stopping to reduce overfitting; tuned decision threshold to prioritise recall for safety-critical detection.
* Developed a Streamlit web app for real-time image and video analysis (frame sampling with OpenCV) and containerised it with Docker for deployment on Hugging Face Spaces / cloud.
* Evaluated with confusion matrix, precision, recall, ROC-AUC; analysed false positives (sunsets, fog) to improve the dataset.

**Skills line:** Python, TensorFlow, Keras, OpenCV, scikit-learn, Transfer Learning, CNN, Streamlit, Docker, Git
Add links: GitHub repo + live demo URL.

Rule: only write numbers you actually got, and be ready to explain every line.
