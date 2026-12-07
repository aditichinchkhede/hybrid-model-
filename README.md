<img width="1672" height="941" alt="image" src="https://github.com/user-attachments/assets/76a4f667-f04f-4798-a444-8b8f7c3828c1" />
Horse vs Human Image Classification using a Hybrid ML Approach

📌 Project Overview
This project implements a hybrid image-classification pipeline to distinguish between images of horses and humans.

Instead of training a complete deep learning model from scratch, it uses ResNet50 (pretrained on ImageNet) to extract image features. These features are then scaled, reduced using Principal Component Analysis (PCA), and classified using XGBoost.

The project demonstrates how deep learning feature extraction can be combined with traditional machine learning techniques.

🎯 Objective
Build an image classification workflow that:
- Loads the Horses or Humans dataset.
- Extracts meaningful visual features using a pretrained ResNet50 model.
- Scales and reduces the extracted features.
- Classifies images using an XGBoost classifier.
- Evaluates the model using classification metrics and a confusion matrix.
- Runs a prediction on an individual image.
- 
🧰 Technologies & Libraries
- Python
- TensorFlow
- TensorFlow Datasets (TFDS)
- Keras
- ResNet50
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
  
⚙️ Project Workflow
The notebook follows a five-phase workflow:
1. Dataset Loading and Exploration
- Loads the horses_or_humans dataset using TensorFlow Datasets.
- Separates the training and testing datasets.
- Identifies the two classes: horses and humans.
- Displays sample images for visual inspection.
- Batches and prefetches the data for efficient processing.
2. Feature Extraction using ResNet50
- Loads ResNet50 with ImageNet pretrained weights.
- Removes the original classification head using include_top=False.
- Uses global average pooling to generate feature vectors.
- Applies the ResNet50-specific preprocessing function.
- Extracts features from the training and testing images.
3. Feature Scaling and Dimensionality Reduction
- Applies StandardScaler to standardize the extracted features.
- Uses Principal Component Analysis (PCA) with 98 components.
- Fits the scaler and PCA on the training features and applies the same transformations to the test features.
4. Classification using XGBoost
- Uses XGBClassifier for binary classification.
- Trains the classifier on the PCA-transformed training features.
- Predicts labels for the test dataset.
5. Model Evaluation and Prediction
- Generates a classification report.
- Displays a confusion matrix.
- Processes an individual image and passes it through the same feature extraction, scaling, PCA and classification pipeline.
  
📊 Model Evaluation
The saved notebook output reports the following results on the test split:
Metric	Class 0	Class 1
Precision	1.00	0.66
Recall	0.48	1.00
F1-score	0.65	0.80
Support	128	128


Overall accuracy: 74%
Confusion Matrix
[[ 62  66]
 [  0 128]]
The class labels are 0 = horses and 1 = humans, as provided by the dataset metadata. These are the outputs recorded in the notebook; results may vary if the model or environment is changed.
📁 Repository Structure
horse-vs-human-hybrid-classification/
│
├── 2_dec_hybrid.ipynb
└── README.md
🚀 Getting Started
1. Clone the repository
git clone <your-repository-url>
cd horse-vs-human-hybrid-classification
2. Install the dependencies
pip install numpy matplotlib tensorflow tensorflow-datasets scikit-learn xgboost
3. Run the notebook
Start Jupyter Notebook:
jupyter notebook
Open 2_dec_hybrid.ipynb and run the cells in sequence.

The Horses or Humans dataset is loaded through TensorFlow Datasets, so an internet connection may be needed the first time it is downloaded.

🖼️ Predicting a New Image
The final section of the notebook loads an individual image, resizes it to 300 × 300, extracts ResNet50 features, applies the fitted scaler and PCA transformation, and predicts its class using XGBoost.

The notebook currently refers to an image named unnamed.png. Place your test image in the notebook's working directory or update the image path in the code before running that section.

💡 Key Learnings
- Working with image datasets using TensorFlow Datasets.
- Using transfer learning with pretrained CNN architectures.
- Extracting deep learning features using ResNet50.
- Applying feature scaling and PCA.
- Combining deep learning with traditional machine learning.
- Training an XGBoost classifier.
- Evaluating classification models using precision, recall, F1-score and a confusion matrix.
  
🔮 Future Improvements
- Tune XGBoost hyperparameters to improve classification performance.
- Experiment with different PCA component counts.
- Compare results with a CNN trained end-to-end.
- Add data augmentation and evaluate its impact.
- Build a simple interface for uploading an image and viewing its prediction.
  
👩‍💻 Author
Aditi Vivek Chinchkhede

Machine Learning | Deep Learning | Artificial Intelligence
