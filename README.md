# Breast Cancer Classification (Benign vs Malignant)

Machine learning models that predict whether a breast tumour is **benign or malignant** from 30 measurements of cell nuclei (Wisconsin Diagnostic Breast Cancer dataset, 569 patients). GDG final project.

## Results

7 models compared on the same test set (114 patients), plus 5-fold cross-validation:

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **97.4%** | 100% | 92.9% | 0.963 | **0.999** |
| Random Forest | 96.5% | 100% | 90.5% | 0.950 | 0.991 |
| SVM | 95.6% | 100% | 88.1% | 0.937 | 0.999 |
| Gradient Boosting | 95.6% | 100% | 88.1% | 0.937 | 0.991 |
| K-Nearest Neighbors | 93.9% | 97.3% | 85.7% | 0.911 | 0.990 |
| Naive Bayes | 93.0% | 97.2% | 83.3% | 0.897 | 0.992 |
| Decision Tree | 93.0% | 92.5% | 88.1% | 0.902 | 0.920 |

**Best model: Logistic Regression.** Every tumour it called malignant really was malignant (100% precision), and it caught 39 of the 42 malignant cases.

## Steps

1. **Cleaning** – dropped the ID and an empty column; no other missing values.
2. **EDA** – class balance, distributions, box plots and a correlation heatmap for benign vs malignant.
3. **Feature selection** – kept the 15 features most correlated with the diagnosis (correlation > 0.5), such as *concave points*, *perimeter*, *radius* and *area*.
4. **Modelling** – 80/20 stratified split, scaling, 7 classifiers, cross-validation.
5. **Evaluation** – accuracy, precision, recall, F1, ROC-AUC and confusion matrices for the top models.

## Files

- `breast_cancer.ipynb` – full notebook with all charts
- `breast_cancer.csv` – the dataset
- `Breast_Cancer_Project_README.pdf` – project report

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook breast_cancer.ipynb
```

## Tech

Python · pandas · scikit-learn · matplotlib · seaborn
