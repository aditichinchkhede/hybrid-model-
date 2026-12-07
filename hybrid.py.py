# Generated from: 2_dec_hybrid.ipynb
# Converted at: 2026-12-07T19:18:33.812Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import numpy as np
import matplotlib.pyplot as plt

import tensorflow_datasets as tfds
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import *
from tensorflow.keras.models import Sequential, Model

import warnings
warnings.filterwarnings('ignore')

data, info = tfds.load("horses_or_humans", split=['train', 'test'], shuffle_files=False, as_supervised=True, with_info=True)

data


info

classes = info.features['label'].names
n_classes = info.features['label'].num_classes
print(classes)
print(n_classes)

train_ds = data[0]
test_ds = data[1]

train_ds

test_ds

def display_dataset_images(ds, nrows=3, ncols=4, figsize=(16,12)):
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize)
    axs = np.ravel(axs)
    i = 0
    for image, label in ds.take(len(axs)):
        plt.sca(axs[i])
        plt.imshow(image.numpy())
        plt.title(f"{classes[label]} - {image.numpy().shape}")
        plt.axis('off')
        i+=1
    plt.show()

display_dataset_images(train_ds)

display_dataset_images(test_ds)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(256).batch(32).prefetch(AUTOTUNE)
test_ds = test_ds.batch(32).prefetch(AUTOTUNE)

# -----------------------------
# Phase 1: Feature Extraction using a Pretrained CNN (ResNet50)
# -----------------------------
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
base_model = ResNet50(weights='imagenet',
                      include_top=False,
                      pooling='avg',       # Global Average Pooling to output a fixed-length vector
                      input_shape=(300, 300, 3))

base_model.summary()

lst = [[2,3,4],[3,5,7],[2,5,6]]

lst

np.concatenate(lst, axis=0)

def extract_features(dataset, model):
    features = []
    labels = []
    for batch in dataset:
        imgs, lbl = batch
        # Preprocess images according to ResNet50 requirements.
        imgs = resnet_preprocess(imgs)
        # Extract features. Using predict in a loop here.
        feats = model.predict(imgs)
        features.append(feats)
        #print(features)
        labels.append(lbl.numpy())
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    return features, labels

X_train, y_train = extract_features(train_ds, base_model)
X_val, y_val = extract_features(test_ds, base_model)

X_train.shape

X_val.shape

X_train

y_train

# -----------------------------
# Phase 2: Scaling and Dimensionality Reduction
# -----------------------------

# Scale features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Apply PCA for dimensionality reduction
# (Adjust n_components based on your needs, explaining ~98% of variance)
from sklearn.decomposition import PCA
pca = PCA(n_components=98)
X_train_pca = pca.fit_transform(X_train_scaled)
X_val_pca = pca.transform(X_val_scaled)

X_train_pca.shape

X_val_pca.shape

# -----------------------------
# Phase 3: Classification with Xgboost Regression
# -----------------------------

%pip install xgboost

import xgboost as xgb
from xgboost import XGBClassifier

# declare parameters
params = {'objective':'binary:logistic',
          "use_label_encoder":True,
          'max_depth': None,
          'learning_rate': 0.001,
          'n_estimators':None,
          "tree_method": "hist",
        }

# instantiate the classifier 
clf = XGBClassifier(**params)

# fit the classifier to the training data
clf.fit(X_train_pca, y_train)

# -----------------------------
# Phase 4: Evaluation Metrics
# -----------------------------

y_pred = clf.predict(X_val_pca)

y_pred

y_val

from sklearn.metrics import confusion_matrix,classification_report

print("Classification Report:")
print(classification_report(y_val, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# -----------------------------
# Phase 5: Try some Predictions
# -----------------------------

img = tf.keras.utils.load_img(
    'unnamed.png', target_size=(300,300)
)

img

img_array = tf.keras.utils.img_to_array(img)

img_array.shape


img_array = resnet_preprocess(img_array)

img_array.shape

img_array = img_array.reshape(1,300,300,3)

img_array.shape

img_features = base_model.predict(img_array)

img_features.shape

scaled_feat = scaler.transform(img_features)

reduced_features = pca.transform(scaled_feat)


reduced_features.shape


predictions = clf.predict(reduced_features)


predictions