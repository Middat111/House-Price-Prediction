import pandas as pd

# === STEP 1: DATA LOADING ===
df = pd.read_csv("train.csv")
print("--- STEP 1: Data Loaded Successfully ---")

# === STEP 2: MISSING VALUES HANDLING ===
# Sirf numbers wale columns select karke unki khali jagah 0 se fill kar rahe hain
numeric_cols = df.select_dtypes(include=['number']).columns
df[numeric_cols] = df[numeric_cols].fillna(0)
print("--- STEP 2: Missing Values Handled ---")

# === STEP 3: FEATURE ENGINEERING ===
# Yahan hum naye columns (features) bana rahe hain jo model ko madad karenge
df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
df['TotalBath'] = df['FullBath'] + (0.5 * df['HalfBath']) + df['BsmtFullBath'] + (0.5 * df['BsmtHalfBath'])

# [FIX]: Aapka banaya hua naya feature jo error de raha tha, humne wapas add kar diya!
df["TotalRooms"] = df["BedroomAbvGr"] + df["TotRmsAbvGrd"]

print("--- STEP 3: Feature Engineering Done ---")


# === STEP 13: IMPORTANT COLUMNS SELECT KARNA ===
# Hum un columns ki list bana rahe hain jo ghar ki price decide karne me ahem hain
features = [
    "GrLivArea",     # Ground floor se upar ka living area
    "BedroomAbvGr",  # Bedrooms ki tadaad
    "FullBath",      # Full bathrooms ki tadaad
    "TotalRooms",    # Kul kamre (Aapka banaya hua column)
    "TotalSF",       # <-- Naya Feature Add Kiya
    "TotalBath"
]

# X me hum sirf inputs (features) rakh rahe hain
X = df[features]

# y me hum target (House Price) rakh rahe hain jo predict karni hai
y = df["SalePrice"]

print("[STEP 13 DONE]: Inputs (X) aur Target (y) ready ho gaye hain.")


# === STEP 14: TRAIN-TEST SPLIT ===
from sklearn.model_selection import train_test_split

# test_size=0.2 ka matlab hai 20% data test (exam) ke liye alag kar lo
X_train, X_test, y_train, y_test = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42
)
print("[STEP 14 DONE]: Data 80% training aur 20% testing me divide ho gaya hai.")


# === STEP 15: LINEAR REGRESSION MODEL TRAINING ===
from sklearn.linear_model import LinearRegression

# Linear Regression ka ek blank model banaya
model = LinearRegression()

# model.fit ka matlab hai computer ko training shuru karwao
model.fit(X_train, y_train)
print("[STEP 15 DONE]: Linear Regression model train ho gaya hai!")


# === STEP 16 & 17: PREDICTION AND ACCURACY ===
from sklearn.metrics import r2_score

# Computer se test data par prices predict karwayin
predictions = model.predict(X_test)

# Check kiya ke computer ke andaze (predictions) asli qeemat (y_test) se kitne milte hain
score = r2_score(y_test, predictions)

print(f"\n[STEP 17 OUTPUT] Linear Regression R2 Score: {score:.2f}")

# --- STEP 18: GRAPH (VISUALIZATION) ---
# Matplotlib library graph banane ke liye istemal hoti hai
import matplotlib.pyplot as plt

# plt.scatter se hum dots wala graph banayenge
# y_test = asli qeemtein, predictions = computer ke andaze
plt.scatter(y_test, predictions, color='blue', alpha=0.5)

# Graph ke neeche aur left side par labels (naam) likhne ke liye
plt.xlabel("Asli Qeemat (Actual Price)")
plt.ylabel("Computer Ka Andaza (Predicted Price)")

# Graph ka title (heading)
plt.title("Linear Regression: Asli vs Computer ka Andaza")

# Graph ko screen par dikhane ke liye
print("\n[STEP 18]: Graph open ho raha hai... Please check your screen!")
plt.show()

# --- STEP 19: RANDOM FOREST REGRESSOR ---
# Scikit-learn library se Random Forest ko import kar rahe hain
from sklearn.ensemble import RandomForestRegressor

# n_estimators=100 ka matlab hai hum 100 chote computer dimage (trees) bana rahe hain
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

# rf_model.fit ka matlab hai un 100 dimageon ko data se sikhana shuru karo
rf_model.fit(X_train, y_train)
print("\n[STEP 19 DONE]: Random Forest Model kamyabi se train ho gaya hai!")

# Ab is naye model se test data par dobara prices predict karwate hain
rf_predictions = rf_model.predict(X_test)

# Random Forest ka naya accuracy score check karte hain
rf_score = r2_score(y_test, rf_predictions)

print(f"[STEP 19 OUTPUT] Random Forest R2 Score: {rf_score:.2f}")
print("--------------------------------------------------")