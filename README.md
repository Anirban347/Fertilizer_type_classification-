# Fertilizer Classification Using Logistic Regression

A machine learning classification project that predicts a fertilizer category from soil properties, nutrient levels, crop type, and environmental conditions. The project uses exploratory data analysis (EDA), data preprocessing, class-imbalance handling with SMOTENC, and Logistic Regression models with hyperparameter tuning.

## Project Overview

Selecting a suitable fertilizer depends on several factors, including the soil's nutrient composition, soil type, crop type, moisture, temperature, and humidity. This project explores whether these inputs can be used to classify the fertilizer label in the available dataset.

**Objective:** Predict the `Fertilizer Name` class using the available soil, crop, nutrient, and environmental features.

> **Note:** This is a classification experiment based on the supplied dataset. Its predictions should not be treated as agronomic advice without validation by qualified agricultural experts and testing on representative field data.

## Dataset

The notebook uses a fertilizer dataset containing **305 records and 9 columns** before preprocessing.

| Feature | Description |
|---|---|
| `Temparature` | Temperature value (column spelling as in the source dataset) |
| `Humidity` | Humidity |
| `Moisture` | Soil moisture |
| `Soil Type` | Soil category |
| `Crop Type` | Crop category |
| `Nitrogen` | Nitrogen level |
| `Potassium` | Potassium level |
| `Phosphorous` | Phosphorous level |
| `Fertilizer Name` | Target class to predict |

The target column is `Fertilizer Name`. The notebook's dataset is a local CSV file and is not included in this repository by default. Add the dataset to your project or update the file path in the notebook before running it. Make sure you have permission to redistribute the dataset before publishing it.

## Workflow

1. **Data collection and understanding**
   - Load the fertilizer CSV file with Pandas.
   - Inspect the shape, columns, data types, summary statistics, and sample records.

2. **Data cleaning and preprocessing**
   - Standardize column names by removing leading and trailing whitespace.
   - Remove duplicate records.
   - Fill missing numerical values using the numerical median.
   - Fill missing `Soil Type` and `Crop Type` values using their respective modes.
   - Encode categorical features and the target label.

3. **Exploratory Data Analysis**
   - Examine feature distributions and fertilizer-class frequencies.
   - Explore relationships between nutrient levels, soil and crop categories, and fertilizer classes.
   - Use visualizations to identify patterns, possible outliers, and class imbalance.

4. **Feature preparation and class imbalance**
   - Separate the input features from the target.
   - Split the data into training and test sets using an 80/20 split and stratification.
   - Apply SMOTENC to the training data to address class imbalance in the mixed numerical/categorical feature set. The test set is kept separate from resampling.

5. **Model training and evaluation**
   - Train a baseline Logistic Regression model.
   - Train Logistic Regression with SMOTENC-resampled training data.
   - Tune Logistic Regression with GridSearchCV and RandomizedSearchCV.
   - Compare models using accuracy, weighted precision, weighted recall, weighted F1-score, and ROC curves.

## Models Compared

- Baseline Logistic Regression
- Logistic Regression with SMOTENC
- Logistic Regression with GridSearchCV
- Logistic Regression with RandomizedSearchCV

## Results

The notebook reports the following test-set comparison:

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-score |
|---|---:|---:|---:|---:|
| Baseline Logistic Regression | 0.9500 | 0.9542 | 0.9500 | 0.9505 |
| Logistic Regression + SMOTENC | 0.9500 | 0.9643 | 0.9500 | 0.9524 |
| Logistic Regression + GridSearchCV | **0.9750** | **0.9786** | **0.9750** | **0.9753** |
| Logistic Regression + RandomizedSearchCV | **0.9750** | **0.9786** | **0.9750** | **0.9753** |

The notebook's GridSearchCV result was:

- **Best parameters:** `C=1`, `class_weight='balanced'`, `l1_ratio=0.75`, `max_iter=200`, `solver='saga'`
- **Best cross-validation accuracy:** `0.9373`

The notebook's RandomizedSearchCV result was:

- **Best parameters:** `C=10`, `class_weight='balanced'`, `l1_ratio=0.75`, `max_iter=200`, `solver='saga'`
- **Best cross-validation accuracy:** `0.9310`

Both tuned models achieved the highest reported test accuracy and weighted F1-score in this experiment. The test set contains 40 observations, so the reported scores should be interpreted with that relatively small evaluation sample in mind.

## Technologies Used

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- imbalanced-learn (SMOTENC)

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn jupyter
```

## How to Run

1. Place the dataset CSV file in the repository (or another accessible location).
2. Open `Logistic_Fertilizer_Type_Classification_FIN_PROJECT.ipynb` in Jupyter Notebook or JupyterLab.
3. Find the `pd.read_csv(...)` cell near the beginning of the notebook.
4. Replace the original local file path with the path to your CSV file. For example:

   ```python
   df = pd.read_csv("data/fertilizer_305_rows.csv")
   ```

5. Run the notebook cells from top to bottom.

## Repository Structure

```text
.
├── Logistic_Fertilizer_Type_Classification_FIN_PROJECT.ipynb
├── data/
│   └── fertilizer_305_rows.csv   # Add the dataset here; not included by default
└── README.md
```

## Key Takeaways

- Fertilizer classification can be explored using soil, crop, nutrient, and environmental features.
- EDA helps reveal class distribution and relationships among the input variables.
- SMOTENC provides a way to oversample minority classes when numerical and categorical features are present.
- Hyperparameter tuning improved the reported test metrics compared with the baseline model in this notebook.
- The dataset is small, so broader validation on additional and independent agricultural data is needed before practical use.

## Future Improvements

- Evaluate the model on a larger, more diverse dataset collected from different regions and seasons.
- Use a preprocessing pipeline so encoding, scaling (if needed), and resampling are fitted only on training folds during cross-validation.
- Revisit the hyperparameter search space and ensure every parameter combination is valid for its selected solver.
- Compare Logistic Regression with other classification algorithms.
- Add a reusable prediction interface and validate predictions with domain experts.

## Author

**Your Name**

Add your GitHub profile or other relevant links here.

## License

No license is specified by this project yet. Add a license file if you intend to allow others to use, modify, or distribute the code.
