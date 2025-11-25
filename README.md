# App Rating Prediction - Machine Learning Project

This notebook implements a machine learning pipeline to predict app ratings based on various app features. The project includes comprehensive data preprocessing, feature engineering, model training, and prediction generation.

## Overview

The notebook processes app data from a Kaggle competition (`app-rating-competition`) and builds regression models to predict app ratings (target variable `Y`). The workflow includes data cleaning, feature engineering, missing value imputation, and multiple model comparisons.

## Getting Started

### Dataset

Download the dataset from Kaggle:
- **Kaggle Dataset Link**: https://www.kaggle.com/competitions/app-rating-competition/data
  - The dataset should include:
    - `train.csv`: Training data with features and target variable `Y`
    - `test.csv`: Test data for making predictions
    - `SampleSubmission.csv`: Template for submission file

### Prerequisites

1. **Python 3.7+** installed on your system
2. **Jupyter Notebook** or **JupyterLab** installed
3. Required Python packages (see Dependencies section)

### Installation Steps

1. **Clone or download this repository**
   ```bash
   # Navigate to your desired directory
   cd /path/to/your/directory
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On macOS/Linux:
   source venv/bin/activate
   
   # On Windows:
   venv\Scripts\activate
   ```

3. **Install required packages**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

4. **Download the dataset**
   - Download the dataset from the Kaggle link above
   - Extract the files to a `data/` directory in your project folder
   - The directory structure should look like:
     ```
     your-project/
     ├── adding-features.ipynb
     ├── README.md
     └── data/
         ├── train.csv
         ├── test.csv
         └── SampleSubmission.csv
     ```

5. **Update file paths in the notebook**
   - Open `adding-features.ipynb`
   - Update the file paths in the data loading cells:
     - Change `/kaggle/input/app-rating-competition/train.csv` to `data/train.csv`
     - Change `/kaggle/input/app-rating-competition/test.csv` to `data/test.csv`
     - Change `/kaggle/input/app-rating-competition/SampleSubmission.csv` to `data/SampleSubmission.csv`

6. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook
   ```
   - This will open Jupyter in your web browser
   - Navigate to and open `AppRatingsPrediction.ipynb`

7. **Run the notebook**
   - Execute cells sequentially using `Shift + Enter` or run all cells using `Cell > Run All`
   - The notebook will process the data, train models, and generate `submission.csv` in the same directory

## Project Structure

The notebook is organized into the following main sections:

1. **Data Loading**
2. **Data Preprocessing**
3. **Data Analysis**
4. **Standardization/Normalization**
5. **Model Training**
6. **Test Data Prediction**

## Data Preprocessing

### Column Removal
- Drops columns `X0` and `X9` as they are not used in the model

### Numeric Column Cleaning
- **X6**: Removes dollar sign (`$`) prefix and converts to float
- **X4**: Removes plus sign (`+`) and commas, converts to float
- **X2**: Converts to float
- **X3**: Handles app size data with "k" (kilobytes) and "M" (megabytes) suffixes
  - Replaces "Varies with device" with null values
  - Converts all sizes to bytes (k × 1000, M × 1,000,000)

### Categorical Column Cleaning
- **X8**: Extracts only the first category when multiple categories are separated by `;` or `,`
- **X10**: Validates entries - if they don't start with a digit or aren't in the training set, replaces with the training set mode

### Encoding
Categorical features (`X1`, `X5`, `X7`, `X8`, `X10`, `X11`) are encoded using Label Encoding:
- **X1**: App categories (e.g., ART_AND_DESIGN, GAME, EDUCATION)
- **X5**: Pricing type (Free/Paid)
- **X7**: Content rating (Everyone, Teen, Mature 17+, etc.)
- **X8, X10, X11**: Other categorical features

### Missing Value Handling
- **X3**: Missing values are imputed using a Linear Regression model trained on non-null X3 values, using other features as predictors

### Feature Engineering
- **Polynomial Features**: Creates polynomial features for X3 (X3 and X3²) to capture non-linear relationships

## Data Analysis

The notebook includes exploratory data analysis:
- **Correlation Heatmap**: Visualizes correlations between features (showing only correlations ≥ 0.1 or ≤ -0.1)
- **Target Distribution**: Histogram with KDE plot showing the distribution of the target variable `Y`

## Standardization

Numeric columns (`X2`, `X3`, `X4`, `X6`) are standardized using `StandardScaler` to ensure all features are on a similar scale, which is important for many machine learning algorithms.

## Model Training

The notebook trains and compares three different regression models:

1. **Random Forest Regressor**
   - 300 estimators
   - Shows training and validation MSE

2. **Linear Regression**
   - Basic linear model
   - Shows training and validation MSE

3. **Elastic Net**
   - Linear regression with L1 and L2 regularization
   - Uses cross-validation to find optimal hyperparameters
   - Final model uses: `alpha=0.01`, `l1_ratio=0.9`

The data is split into 80% training and 20% validation sets for model evaluation.

## Prediction

The final Elastic Net model is trained on the full training dataset and used to make predictions on the test data. Predictions are saved to `submission.csv` in the format required for the competition.

## Dependencies

The notebook requires the following Python libraries:
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`

## Data Requirements

The notebook requires the following CSV files:

- `train.csv`: Training data with features and target variable `Y`
- `test.csv`: Test data for making predictions
- `SampleSubmission.csv`: Template for submission file

**Note**: 
- When running on Kaggle, the files are expected in `/kaggle/input/app-rating-competition/`
- When running locally, place the files in a `data/` directory and update the file paths in the notebook accordingly (see Getting Started section)

## Output

The notebook generates:
- `submission.csv`: Predictions for the test dataset in the competition format

## Notes

- Invalid target values (Y > 5) are removed from the training data
- The notebook includes several warnings related to pandas future deprecations, which don't affect functionality
- The final model selected is Elastic Net, which provides a good balance between bias and variance

