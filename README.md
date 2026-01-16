# Spam Detector with Perceptrons

This project demonstrates a practical application of **Artificial Intelligence** for cybersecurity: detecting spam emails using perceptrons.

It includes both a **from-scratch implementation using NumPy** and the **scikit-learn Perceptron**, showing how a binary classifier works in practice.
## Features

- Binary classification using a perceptron.
- Training a perceptron from scratch (NumPy) and using `scikit-learn`.
- Evaluation with **accuracy**, **confusion matrix**, and **classification report**.
- Visualization of decision boundaries in 2D using PCA.
- Standardization of features to improve model performance.

## Dataset

The dataset `emails_spam.csv` includes the following features:

- `n_links`: Number of links in the email.
- `suspicious_words`: Number of suspicious words detected.
- `has_attachment`: Whether the email has an attachment (0/1).
- `unknown_domain`: Whether the sender's domain is unknown (0/1).
- `spam`: Label (0 = not spam, 1 = spam)



## How to Run

1. Install dependencies:
   ```pip install -r requirements.txt```
2. Run the script:
    ```python SpamDetectorAI.py```
