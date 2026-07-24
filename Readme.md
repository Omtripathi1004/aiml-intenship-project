# Crop Yield Prediction

This is my internship project where I built a simple ML model to predict crop yield using Linear Regression.

## About the Project

In this project, I used a crop dataset (`crop_dataset.csv`) that has information like crop name, state, season, rainfall, fertilizer, pesticide, etc. The goal is to predict the **Yield** of a crop based on these features.

I first did some basic data exploration (EDA) to understand the data, then trained a Linear Regression model on it.

## Dataset

The dataset has these columns:

- `Crop name` – name of the crop
- `Crop year` – year
- `Season` – like Kharif, Rabi, etc.
- `State` – which state in India
- `Area` – area of cultivation
- `Average rainfall` – rainfall in that region
- `Fertilizer` – how much fertilizer was used
- `Pesticide` – how much pesticide was used
- `Yield` – this is what we are trying to predict

## What I Did

### EDA (Exploratory Data Analysis)

I made a few charts to understand the data better:

1. **Crop-wise Average Rainfall** – bar chart
2. **Yield Distribution** – scatter plot of yield vs crop year
3. **Rainfall vs Yield** – scatter plot
4. **State-wise Average Yield** – horizontal bar chart

### Model

- Used **Linear Regression** from scikit-learn
- Did **One-Hot Encoding** for categorical columns (Crop name, State, Season)
- Split the data into 80% train and 20% test
- Checked performance using R² Score, MAE, and MSE
- Also plotted Actual vs Predicted Yield

### User Input

After the model is trained, the program asks the user to enter details like crop name, year, season, state, area, rainfall, fertilizer, and pesticide. Then it predicts the yield.

## How to Run

1. Install the required libraries:

   ```
   pip install pandas matplotlib scikit-learn
   ```

2. Make sure `crop_dataset.csv` is in the same folder as `project.py`.

3. Run the script:

   ```
   python project.py
   ```

4. It will show some charts first, then ask you to enter inputs for prediction.

## Libraries Used

- Pandas
- Matplotlib
- Scikit-learn

## Files

```
project/
├── project.py          # main code
├── crop_dataset.csv    # dataset
└── Readme.md           # this file
```

## Note

This project was made as part of my internship for learning purposes.
