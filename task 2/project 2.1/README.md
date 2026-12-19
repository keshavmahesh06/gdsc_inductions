# Laptop Price Estimator

## Project Overview

The Laptop Price Estimator is a machine learning project that predicts the market price of a laptop based on its hardware specifications and features.

The project uses regression algorithms to learn the relationship between laptop specifications, such as RAM, processor, graphics card, storage, and display resolution, and their corresponding prices.

## Dataset

**Dataset:** Laptop Specifications and Price Prediction Dataset (Kaggle)

The dataset contains 1,303 laptop records and 12 original columns, including:

- Company
- Laptop Type
- Screen Size
- Screen Resolution
- CPU
- RAM
- Memory
- GPU
- Operating System
- Weight
- Price

**Target variable:** Price

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Examined dataset dimensions, data types, and statistical summaries.
- Checked for missing values and duplicate records.
- Analysed the distribution of laptop prices.
- Visualised relationships between laptop specifications and prices.
- Compared prices across different laptop brands and types.

### 2. Data Preprocessing and Feature Engineering

- Removed the redundant index column.
- Converted RAM and Weight into numerical values.
- Extracted SSD and HDD storage capacities.
- Extracted CPU brand, family, and processing speed.
- Extracted GPU brand and family.
- Extracted screen width and height.
- Created Touchscreen and IPS features.
- Calculated Pixels Per Inch (PPI).
- Grouped similar operating system categories.
- Removed original columns that were replaced by engineered features.

### 3. Model Development

Three regression models were trained and compared:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

Categorical features were encoded using One-Hot Encoding, while numerical features were standardised.

An 80:20 train-test split was used to evaluate model performance.

Preprocessing was implemented using Scikit-learn pipelines to prevent data leakage.

### 4. Model Evaluation

The models were evaluated using three metrics:

- **R² Score:** Measures how well the model explains variations in laptop prices.
- **Mean Absolute Error (MAE):** Measures the average absolute prediction error.
- **Root Mean Squared Error (RMSE):** Measures prediction error while penalising larger errors.

The results are presented in a comparison table in the notebook.

### 5. Feature Importance

Permutation importance was used to identify the most influential features for the best-performing model.

A bar chart was generated to visualise the top 15 features contributing to price predictions.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

##

## Results

The three regression models were compared using R² Score, MAE, and RMSE.

**Gradient Boosting achieved the best performance**, with the following results:

| Evaluation Metric |     Score |
| ----------------- | --------: |
| R² Score          |    0.8383 |
| MAE               |  9,731.34 |
| RMSE              | 15,271.48 |

## Conclusion

In this project, we trained and compared three regression models: Linear Regression, Random Forest, and Gradient Boosting to predict laptop prices based on their specifications.

Among the three models, **Gradient Boosting achieved the highest R² score of 0.8383**, with an MAE of 9731.34 and an RMSE of 15271.48.

I would choose **Gradient Boosting for deployment** because it demonstrated the best overall performance on the test dataset. The feature importance analysis also helped identify the laptop specifications that contribute most to price predictions.

Overall, this project demonstrates how machine learning can be used to estimate laptop prices from hardware and display specifications.

## Coding Agent Declaration

**Coding Agent Used:** ChatGPT (OpenAI)

**Purpose of Use:**

- Used ChatGPT to understand the project requirements and plan the implementation.
- Used it for guidance on exploratory data analysis and feature engineering.
- Used it to generate and understand Python code for data preprocessing and regression models.
- Used it for assistance with model evaluation, visualisation, and debugging.
- Used it to prepare project documentation.

The generated code was reviewed, executed, and tested as part of the project development process.
