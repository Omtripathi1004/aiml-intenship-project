import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error,precision_score
from sklearn.model_selection import train_test_split
df = pd.read_csv("crop_dataset.csv", low_memory= True)

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df.duplicated())
df = df.drop(axis = 1 , columns = ["Column"])
X = df.drop(columns="Yield")
y = df["Yield"]
# EDA

# 1. Crop-wise  Average rainfall 

plt.figure(figsize = (10,8))
plt.bar(df["Crop name"],df["Average rainfall"],color = "gold")
plt.xlabel("Crop Name ")
plt.ylabel("Average Rainfall")
plt.title("Crop-wise average rainfall ")
plt.show()

# 2. Yield Distribution

plt.figure(figsize= (8,6))
plt.scatter(df["Yield"],df["Crop year"],color = "red")
plt.xlabel("Yield")
plt.ylabel("Year")
plt.grid()
plt.title("Yield Distribution")
plt.show()

# Rainfall vs Yield 

plt.figure(figsize= (8,6))
plt.scatter(df["Average rainfall"],df["Yield"] )
plt.xlabel("Average rainfall")
plt.ylabel("Yield")
plt.grid()
plt.title("Yield Distribution")
plt.show()

# 4. State-wise average yield

state_avg= df.groupby("State" , as_index=False)["Yield"].mean()
print(state_avg)
plt.figure(figsize= (8,6))
plt.barh(state_avg["State"],state_avg["Yield"], color  = "pink" )
plt.xlabel("Average Yield")
plt.ylabel("State")
plt.title("State-wise average yield")
plt.show()

# feature Scaling

X = pd.get_dummies(X,columns = ["Crop name","State","Season"])
print(X)
train_columns = X.columns


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size= 0.20,random_state=564)

model = LinearRegression()
model.fit(X_train,y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test,y_pred)
mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)

print(f'Mean Absolute Error: {round(mae, 2)}')
print(f'Mean Squared Error: {round(mse, 2)}')
print(f'R-squared: {round(r2, 4)}')

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.7)
plt.xlabel('Actual Yield')
plt.ylabel('Predicted Yield')
plt.title('Actual vs Predicted Yield')
plt.grid(True)
plt.show()

# user input part

crop = input("Enter Crop Name: ")
year = int(input("Enter Crop Year: "))
season = input("Enter Season: ")
state = input("Enter State: ")
area = float(input("Enter Area: "))
rainfall = float(input("Enter Average Rainfall: "))
fertilizer = float(input("Enter Fertilizer Used: "))
pesticide = float(input("Enter Pesticide Used: "))

# creating a new dataframe

newdf = pd.DataFrame({
    "Crop year": [year],
    "Crop name": [crop],
    "Season": [season],
    "State": [state],
    "Area": [area],
    "Average rainfall": [rainfall],
    "Fertilizer": [fertilizer],
    "Pesticide": [pesticide]
})

newdf = pd.get_dummies(newdf)

newdf =  newdf.reindex(columns = train_columns,fill_value=0)

prediction = model.predict(newdf)
print(f"Prediction Crop Yield: {prediction[0]:.2f}tons")