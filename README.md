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
- 📡 **API Integration**: Load live data from web APIs, and serve your trained models as an API (see below).  

---

### **API Integration**

**Load data from an API.** Click **Load from an API** in the sidebar (or on the start page) and enter the endpoint's URL. Any REST API that returns JSON or CSV works: your shop's orders, payments, CRM contacts, a published Google Sheet, weather, finance or public-data APIs. Three keyless examples are built in to try it out (USGS earthquakes, Open-Meteo weather, GitHub issues).

- **Any JSON shape**: a list of records, records under a key such as `data` or `results` (found automatically, or set "Where the records are"), column-oriented JSON, GeoJSON (points become latitude/longitude), and objects keyed by date or id. Nested fields are flattened into columns like `address.city`.
- **Authentication**: bearer token, API key in a header or in the URL, or username and password. Secrets are kept only for the browser session: never saved, logged or shown in error messages.
- **Pagination**: page numbers, offset/limit, a next-page URL or cursor in the response, or a `Link` header, up to a page limit you choose.
- **Live data**: **Refresh now**, or **Auto-refresh** every minute to every hour while the page is open. If the columns stay the same, your choices in every tab and your cleaning settings are kept, so statistics, charts and outliers update in place.
- **Safety**: the app's server only fetches public `http(s)` addresses, so the app can't be used to reach your private network (e.g. cloud metadata endpoints). To use an API on your own machine or network, start the app with `AUTOMATOR_ALLOW_PRIVATE_URLS=1`. Responses are limited to 50 MB, and 1,000,000 rows in total.

To save APIs you use often (with their keys) instead of typing them each time, add them to `.streamlit/secrets.toml` (keep this file out of git). They appear under **Start from** in the dialog:

```toml
[apis.orders]
label = "Shop orders"
url = "https://api.myshop.com/v1/orders?status=paid"
auth = "bearer"            # none, bearer, header, query or basic
secret = "your-token"
pagination = "page"        # none, page, offset, next_url, cursor or link_header
records_path = "data"      # optional: where the records are
max_pages = 20
```

**Serve a model as an API.** Train a model in the Model tab, click **Download model**, then:

```bash
python backend/serve_model.py model_price.joblib --port 8000
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"rows": [{"carat": 0.7, "cut": "Ideal", "color": "G", "clarity": "SI1"}]}'
```

It returns `{"predictions": [...]}` (plus `confidence` and `probabilities` for classification); `GET /` lists the columns the model expects. Other apps, spreadsheets or scripts can then get predictions over HTTP. It listens only on this machine unless you pass `--host 0.0.0.0`. Set `AUTOMATOR_API_TOKEN` to require a bearer token. Only serve model files you made or trust: loading a `.joblib` file can run code.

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
├── serve_model.py     # serves a downloaded model as a prediction API (Flask)
├── modules/
│   ├── EDA.py         # cleaning + descriptive statistics
│   ├── DataViz.py     # plotting functions
│   ├── outlierdetector.py  # outlier detection methods
│   ├── apiclient.py        # loading data from web APIs (JSON / CSV, auth, pagination)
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
