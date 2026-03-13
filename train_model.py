import logging
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix
import numpy as np

# Configure the logging module
logging.basicConfig(
    filename="training.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# Load the Wine dataset (customization vs. original Iris)
data = load_wine()
X, y = data.data, data.target

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Initialize the Logistic Regression model
model = LogisticRegression(max_iter=10000)

# Logging important information
logging.info("Starting model training on Wine dataset...")
logging.info(f"Number of training samples: {len(X_train)}")
logging.info(f"Number of testing samples: {len(X_test)}")
logging.info(f"Number of features: {X.shape[1]}")
logging.info(f"Target classes: {list(data.target_names)}")

# Training the model and logging progress
model.fit(X_train, y_train)
logging.info("Model training completed.")

# Evaluate the model
predictions = model.predict(X_test)
score = model.score(X_test, y_test)
logging.info(f"Model accuracy on test data: {score:.2f}")

# Additional metrics
f1 = f1_score(y_test, predictions, average="weighted")
conf_matrix = confusion_matrix(y_test, predictions)

tp = np.diag(conf_matrix)
tn = np.sum(conf_matrix) - (np.sum(conf_matrix, axis=0) + np.sum(conf_matrix, axis=1) - tp)
fp = np.sum(conf_matrix, axis=0) - tp
fn = np.sum(conf_matrix, axis=1) - tp

# Per-class error rates and global averages (scalars for Logstash parsing)
fp_rate = np.where(fp + tn > 0, fp / (fp + tn), 0.0)
fn_rate = np.where(fn + tp > 0, fn / (fn + tp), 0.0)
mean_fp_rate = float(np.mean(fp_rate))
mean_fn_rate = float(np.mean(fn_rate))

# Log additional metrics
logging.info(f"F1 Score: {f1:.2f}")
logging.info(f"True Negative (per class): {tn}")
logging.info(f"False Positive (per class): {fp}")
logging.info(f"False Negative (per class): {fn}")
logging.info(f"True Positive (per class): {tp}")
logging.info(f"False Positive Rate: {mean_fp_rate:.4f}")
logging.info(f"False Negative Rate: {mean_fn_rate:.4f}")

# Log model parameters
logging.info(f"Model coefficients: {model.coef_}")
logging.info(f"Model intercept: {model.intercept_}")
