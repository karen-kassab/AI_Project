# AI Project - Decision Tree on Extended Iris Dataset

This project implements a custom Decision Tree classifier in Python and applies it to an extended version of the Iris dataset.

The goal is not only to classify flowers, but also to analyze prediction confidence, confusion matrix, overfitting, missing attributes, feature contributions, and correlated attributes.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## Project Features

- Custom Decision Tree implementation
- Entropy and information gain calculation
- Train/test split
- Prediction with confidence score
- Confusion matrix visualization
- Overfitting analysis using validation data
- Prediction with missing/ignored attributes
- Approximate attribute contribution analysis
- Contribution visualization with graphs
- Correlation analysis between attributes

---

## Project Structure

```text
AI_Project/
├── data/
│   └── iris_extended.csv
├── src/
│   ├── DecisionTree.py
│   ├── main.py
│   ├── item1.py
│   ├── item2.py
│   ├── item3.py
│   ├── item4.py
│   ├── item5.py
│   ├── item6.py
│   ├── item7.py
│   └── item8.py
├── outputs/
│   └── generated graphs and results
└── README.md
```

---

## How to Run

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Run the main program:

```bash
source venv/bin/activate
cd src
python main.py
```

You can also run each item separately:

```bash
python item1.py
python item2.py
python item3.py
python item4.py
python item5.py
python item6.py
python item7.py
python item8.py
```

---

## Main Analysis Items

### Item 1 - Prediction and Confidence
Selects a random test instance, predicts its class, and displays the confidence score.

### Item 2 - Confusion Matrix
Evaluates the model on the test set and generates a confusion matrix to identify classification errors.

### Item 3 - Overfitting Analysis
Compares training accuracy and validation accuracy to detect possible overfitting.

### Item 4 - Prediction with Missing Attributes
Tests how the decision tree behaves when one attribute is ignored during prediction.

### Item 5 - Approximate Additivity
Checks whether the sum of attribute contributions approximates the difference between full prediction and baseline prediction.

### Item 6 - Contributions of Two Instances from the Same Class
Compares feature contributions for two correctly classified instances from the same class.

### Item 7 - Correct vs Incorrect Classification
Compares feature contributions between a correctly classified instance and an incorrectly classified one.

### Item 8 - Correlated Attributes
Analyzes the most correlated feature pairs and discusses how correlation can affect feature contribution interpretation.

---

## Generated Outputs

The project generates visual results in the `outputs/` folder, including:

- Confusion matrix
- Attribute contribution charts
- Correct vs incorrect classification contribution graphs

---

## Learning Objectives

Through this project, I practiced:

- Implementing a machine learning model from scratch
- Understanding entropy and information gain
- Evaluating model performance
- Interpreting predictions
- Handling missing attributes in decision trees
- Analyzing feature importance and correlation

---

## Author

Karen Kassab & Yasmin Koudair