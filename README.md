# 💻 Laptop Price Prediction — Machine Learning Project

---

## 📘 Project Overview
This project predicts the **price of a laptop** based on its technical specifications such as **brand, processor, RAM, storage, display type, GPU, and operating system**.  
It demonstrates a complete end-to-end ML workflow — from data collection and cleaning to feature engineering, model building, evaluation, and deployment.

---

## 🎯 Objectives
- Analyze laptop specifications to uncover trends affecting price  
- Engineer and preprocess features to enhance model learning  
- Train and evaluate multiple regression models  
- Compare model performance and select the best predictor  
- Deploy a Flask web application for real-time price prediction  

---

## 📂 Dataset Description
- **Dataset Source:** Laptop Price Data  
- **Columns in Dataset:**

| Column Name       | Description |
|------------------|-------------|
| Company           | Laptop manufacturer (Apple, Dell, HP, etc.) |
| TypeName          | Laptop type (Ultrabook, Gaming, Notebook, etc.) |
| Inches            | Screen size in inches |
| ScreenResolution  | Display resolution and type (e.g., IPS, Retina) |
| Cpu               | Processor name and speed |
| Ram               | RAM size in GB |
| Memory            | Storage configuration (SSD, HDD, Hybrid, etc.) |
| Gpu               | Graphics card name |
| OpSys             | Operating system |
| Weight            | Laptop weight in kg |
| Price             | Target variable — Laptop price in ₹ |

---

## 🧭 Methodology
- **Data Cleaning:** Removed unnecessary columns, converted units (RAM → GB, Weight → kg), handled missing values, and checked for duplicates ✅  
- **Exploratory Data Analysis (EDA):** Identified trends and correlations between specs and price  
- **Feature Engineering:** Extracted touchscreen, IPS, PPI, CPU brand, memory splits, GPU brand, OS simplification  
- **Model Development:** Linear Regression, Ridge, Lasso, KNN, Decision Tree, Random Forest, Extra Trees, AdaBoost, Gradient Boost, XGBoost, Stacking, Voting Regressor  
- **Evaluation:** R², MAE metrics  
- **Deployment:** Flask web app for real-time predictions  

---

## 🧩 Machine Learning Project Life Cycle & Code Highlights

| Stage                   | Key Code & Steps |
|-------------------------|-----------------|
| 1️⃣ Problem Definition   | Predict laptop price based on specs |
| 2️⃣ Data Collection      | `pd.read_csv("laptop_data.csv")` |
| 3️⃣ Data Inspection      | `.info(), .head(), .describe()` |
| 4️⃣ Cleaning             | Remove index, convert units, check duplicates |
| 5️⃣ Feature Engineering  | Extract touchscreen, IPS, PPI, CPU brand, memory types, GPU brand |
| 6️⃣ Encoding             | `OneHotEncoder` for categorical columns |
| 7️⃣ Model Training       | Train multiple regression models |
| 8️⃣ Evaluation           | `r2_score(), mean_absolute_error()` |
| 9️⃣ Prediction & Saving  | `pickle.dump(pipe, open('pipe.pkl','wb'))` |

---

## 📈 Results

| Model               | R² Score  | MAE           | Notes |
|--------------------|-----------|---------------|-------|
| Linear Regression   | 0.8073   | 0.2102        | Baseline model |
| Ridge Regression    | 0.8127   | 0.2093        | L2 regularization |
| Lasso Regression    | 0.8072   | 0.2111        | L1 regularization |
| KNN                 | 0.8009   | 0.1941        | Non-parametric |
| Decision Tree       | 0.8372   | 0.1844        | Non-linear model |
| SVM                 | 0.8083   | 0.2024        | Support Vector Machine |
| Random Forest       | 0.8873   | 0.1586        | Ensemble of trees, high accuracy |
| Extra Trees         | 0.8851   | 0.1615        | More randomized ensemble |
| AdaBoost            | 0.7917   | 0.2298        | Boosting technique |
| Gradient Boost      | 0.8821   | 0.1592        | Gradient-based boosting |
| XGBoost             | 0.8771   | 0.1626        | Optimized boosting |
| Voting Regressor    | 0.8897   | 0.1581        | Combines multiple models, top performer |
| Stacking Regressor  | 0.8816   | 0.1650        | Layered ensemble model |

**Insights:**  
- Ensemble models like **Random Forest, Extra Trees, Voting, and Stacking** outperform simpler linear models.  
- Voting Regressor achieved the **highest R² (0.8897) and lowest MAE (0.1581)**, making it the most accurate model.  
- Linear models and KNN capture general trends but underperform compared to tree-based ensembles.

---

## 💡 Insights
- Higher RAM, SSD, powerful CPU & GPU, and premium OS increase laptop price  
- Apple laptops and Gaming/Workstation types are the most expensive  
- Screen size & PPI moderately influence price  

---

## 🧠 Conclusion
- Built a complete ML pipeline for laptop price prediction  
- Engineered meaningful features from raw data  
- Tree-based models, especially **Voting Regressor and Stacking/XGBoost**, performed best  
- Flask app enables **real-time price predictions**  

---

## 🛠️ Tools & Libraries
- Python 3.x  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  
- Flask, Pickle  
- Jupyter Notebook / PyCharm  

---

## 🚀 Future Improvements
- Hyperparameter tuning using GridSearchCV  
- Deploy on cloud platforms like Render or Railway for global access  
- Integrate GPU-accelerated models for faster inference  

---

## 📎 Files in Repository
| File               | Description |
|-------------------|-------------|
| Laptop Price Predictor.ipynb | Main notebook with data analysis & model building |
| laptop_data.csv   | Dataset file |
| pipe.pkl          | Saved trained model pipeline |
| app.py            | Flask application file |
| templates/index.html | Web interface for input & prediction |

---

## 🧑‍💻 Author
Eshita Adhikary  
Data Science & Machine Learning Enthusiast  
📫 [eshita.adhikary91@example.com](mailto:eshita.adhikary91@example.com) | 🌐 [LinkedIn](https://www.linkedin.com/feed/)
