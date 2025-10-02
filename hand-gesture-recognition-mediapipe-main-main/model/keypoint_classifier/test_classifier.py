from keypoint_classifier import KeyPointClassifier

# initialize classifier
classifier = KeyPointClassifier()

# create some dummy keypoints (replace with actual keypoints later)
dummy_keypoints = [0.0] * 42  # adjust if your model expects different input length

# classify
result = classifier.classify(dummy_keypoints)
print("Predicted class:", result)
