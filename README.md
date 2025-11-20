\# Spam Detector with Perceptrons



This project demonstrates a practical application of \*\*Artificial Intelligence\*\* for cybersecurity: detecting spam emails using perceptrons.



It includes both a \*\*from-scratch implementation using NumPy\*\* and the \*\*scikit-learn Perceptron\*\*, showing how a binary classifier works in practice.



This project you can understand the perceptron algorithm as a binary classifier, Comparing a manual implementation versus a library implementation, Exploring feature scaling and its effect on learning and Visualizing how the perceptron separates classes in a 2D projection using PCA.



\## Features



\- Binary classification using a perceptron.

\- Training a perceptron from scratch (NumPy) and using `scikit-learn`.

\- Evaluation with \*\*accuracy\*\*, \*\*confusion matrix\*\*, and \*\*classification report\*\*.

\- Visualization of decision boundaries in 2D using PCA.

\- Standardization of features to improve model performance.



\## Dataset



The dataset `emails\_spam.csv` includes the following features:



\- `n\_links`: Number of links in the email.

\- `suspicious\_words`: Number of suspicious words detected.

\- `has\_attachment`: Whether the email has an attachment (0/1).

\- `unknown\_domain`: Whether the sender's domain is unknown (0/1).

\- `spam`: Label (0 = not spam, 1 = spam)



\#



> You can expand the dataset with more examples or additional features to improve model accuracy.

\- Increase the dataset with more examples (rows in the CSV) and retrain the model.

\- Test different learning rates (lr) and number of epochs in the scratch perceptron.

\- Compare results with and without StandardScaler to see the effect of feature scaling.

\- Add new features, such as email length, number of attachments, or domain reputation, to improve classification.



\## How to Run



1\. Install dependencies:

&nbsp;  ```pip install -r requirements.txt```

2\. Run the script:

&nbsp;   ```python SpamDetectorAI.py```



