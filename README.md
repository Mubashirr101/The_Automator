# **The Automator**

## 🚀 Automating the Entire Analysis Workflow  
*(Probably the most ambitious project I've ever planned XD!!)*

---

### **Project Overview**  
The Automator is designed to simplify data analysis by automating the entire workflow. From data ingestion and cleaning to building models, making predictions, generating visualizations, and summarizing results, this project aims to handle it all with minimal user intervention.

Live at -> [automator.mubashirshaikh.com](https://automator.mubashirshaikh.com/)

---

### **Key Features**  
- 📁 **Upload CSV Files**: Upload a CSV in the sidebar, or try the app with built-in sample data. Comma, semicolon, tab or pipe delimited; UTF-8 or Latin-1/Windows-1252; `1,234`-style numbers are read as numbers.  
- 🧹 **Automatic Cleaning**: Pick the columns to fill and a method: **Smart fill** (a machine-learning imputer that predicts each value from the other columns; large files train several columns in parallel) or **Quick fill** (median for numbers and dates, most common value for text; instant). Then switch between the original and cleaned data. Cleaned results are cached on disk (`~/.cache/the_automator/cleaned`, last 20 results; set `AUTOMATOR_CACHE_DIR` to move it), so re-cleaning the same file is instant, even after a restart.  
- 🌗 **Light and Dark Mode**: Follows your system setting; switch any time in ⋮ menu → Settings. Charts are drawn to match the theme.  
- 🗂️ **Overview**: Row/column counts, missing values, duplicates, a per-column summary and a data preview.  
- 📊 **Statistics**: 7 kinds of descriptive statistics, filterable by metric and column, downloadable as CSV.  
- 📈 **Visualizations**: 26 charts in 8 categories (distributions, relationships, time series, outliers...), downloadable as PNG.  
- 🎯 **Outlier Detection**: 14 methods: per column (z-score, modified z-score, IQR, Grubbs, generalized ESD) and across columns (robust Mahalanobis, Isolation Forest, LOF, One-Class SVM, kNN, DBSCAN, k-means, Gaussian mixture, PCA). Interactive chart, outlier table, and downloads of the outlier rows or the data without them.  
- 🤖 **Model Creation**: Pick a column to predict; classification or regression is detected automatically. Five models (logistic/ridge regression, k-nearest neighbours, decision tree, random forest, gradient boosting) are trained and compared against a baseline on held-back test rows. The best one is kept, optionally tuned with cross-validation. See its scores, a confusion matrix / ROC curve or predicted-vs-actual chart, which columns matter most, and whether it overfits. ID, free-text and near-empty columns, and columns that would give the answer away, are left out by default. Predict one row from a form or a whole CSV, and download the predictions or the trained model (joblib).  
- 📡 **API Integration** *(planned)*: Support for live data sources.  

---

### **Why This Project?**  
As a Computer Science Grad and current Data science PostGrad, I wanted to create something that combines my existing knowledge of Python Programming , SQL, Software dev in general, while exploring new tools like Flask, APIs, and frontend frameworks. 
The Automator is the culmination of this learning journey where I'll be getting my hands deep into DS/ML concepts and practically applying them here.

---

### **Tech Stack**  
- **App / UI**: Python, Streamlit  
- **Data Handling**: Pandas, NumPy, verstack (NaN imputation)  
- **Visualization**: Matplotlib, Seaborn, Plotly, etc  
- All the libraries used are listed in `requirements.txt`

---

### **Project Structure**  
```
backend/
├── main.py            # Streamlit app (entry point)
├── modules/
│   ├── EDA.py         # cleaning + descriptive statistics
│   ├── DataViz.py     # plotting functions
│   ├── outlierdetector.py  # outlier detection methods
│   ├── modeltrainer.py     # model creation: feature plan, training, comparison, prediction
│   ├── scaling.py          # numeric features: fill gaps + standardise / normalise
│   ├── lblenc.py           # text features: one-hot encoding; target label encoding
│   └── regulator.py        # overfitting / underfitting check, hyperparameter tuning
└── prototypes/        # early Flask prototype and exploration notebook (not used by the app)
```

---

### **Setup Instructions**  
1. Clone this repository:  
   ```bash
   git clone https://github.com/Mubashirr101/The_Automator
   cd The_Automator
   ```

2. Create a virtual environment and install dependencies (Python 3.11):  
   ```bash
   python -m venv venv
   venv\Scripts\activate   # For Windows
   source venv/bin/activate  # For macOS/Linux
   pip install -r requirements.txt
   ```

3. Run the app:  
   ```bash
   streamlit run backend/main.py
   ```

---

### **Future Scope**  
I plan to scale The Automator to include features like real-time data analysis, interactive dashboards, and support for multiple file formats. The ultimate goal is to make data analysis accessible to everyone, regardless of their technical expertise.

---

**NOTE:** This project is in development and the above mentioned features are being added gradually.
