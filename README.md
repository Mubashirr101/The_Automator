# **The Automator**

## 🚀 Automating the Entire Analysis Workflow  
*(Probably the most ambitious project I've ever planned XD!!)*

---

### **Project Overview**  
The Automator is designed to simplify data analysis by automating the entire workflow. From data ingestion and cleaning to building models, making predictions, generating visualizations, and summarizing results, this project aims to handle it all with minimal user intervention.

Live at -> [automator.mubashirshaikh.com](https://automator.mubashirshaikh.com/)

---

### **Key Features**  
- 📁 **Many Data Sources**: Upload a file (CSV/TSV, Excel with any number of sheets, JSON, Parquet, ZIP, SQLite), open a link (Google Sheets, Google Drive, Dropbox, OneDrive, GitHub, S3 or any web address), call a web API, query a database (PostgreSQL, MySQL, BigQuery, Snowflake), or paste cells from a spreadsheet. Or try the app with built-in sample data. See [Data Sources](#data-sources) below.  
- 🧹 **Automatic Cleaning**: Pick the columns to fill and a method: **Smart fill** (a machine-learning imputer that predicts each value from the other columns; large files train several columns in parallel) or **Quick fill** (median for numbers and dates, most common value for text; instant). Then switch between the original and cleaned data. Cleaned results are cached on disk (`~/.cache/the_automator/cleaned`, last 20 results; set `AUTOMATOR_CACHE_DIR` to move it), so re-cleaning the same file is instant, even after a restart.  
- 📱 **Any Screen Size**: Works on phones, tablets, laptops and wide monitors. Cards, figures and buttons wrap to fit the screen, and each tab's settings sit beside the results on wide screens or above them on narrow ones. On a phone, open the sidebar (upload and cleaning) with » at the top left.  
- 🌗 **Light and Dark Mode**: Switch with **Light / Dark / Auto** at the top of the sidebar (or in the ⋮ menu at the top right); Auto follows your device. Your choice is remembered in your browser, and charts are drawn to match the theme.  
- 🗂️ **Overview**: Row/column counts, missing values, duplicates, a per-column summary and a data preview.  
- 🔎 **Row Filters**: Under **Filter rows** in the sidebar, pick columns and keep only the rows you want (a range for numbers, a date range, chosen values for categories, or text that a column contains). Every tab, the dashboard and the model then use the filtered rows; the filters are shown under the title and in dashboard exports.  
- 💡 **Insights**: A **data quality report** finds problems that mislead an analysis (placeholders like "N/A" or "-", numbers or dates stored as text, stray spaces, the same value spelled several ways, constant or mostly-empty columns, impossible values such as negative prices or ages over 120, duplicate rows, near-duplicate column names, extreme values) and fixes each one, or all of them, in a click; every fix can be undone. **Findings** describe the data in plain English: which columns move together, which groups differ (e.g. "fare is 161% above average for First class"), trends over time, lopsided columns, categories that dominate, and missing data, each with the statistic behind it. Add the findings to the dashboard or download them.  
- 📊 **Statistics**: 7 kinds of descriptive statistics, filterable by metric and column, downloadable as CSV.  
- 📈 **Visualizations**: 26 charts in 8 categories (distributions, relationships, time series, outliers...), downloadable as PNG.  
- 🧮 **Pivot Tables**: Group by any columns (dates by day, week, month, quarter or year) and summarise values with sum, average, median, min, max, count or distinct count; split by another column to get a cross-tab; show values, % of total or % of row; with a total row, a bar, line or heatmap chart, a one-line summary of the biggest and smallest group, a CSV download, and an **Add to dashboard** button.  
- 🎯 **Outlier Detection**: 14 methods: per column (z-score, modified z-score, IQR, Grubbs, generalized ESD) and across columns (robust Mahalanobis, Isolation Forest, LOF, One-Class SVM, kNN, DBSCAN, k-means, Gaussian mixture, PCA). Interactive chart, outlier table, and downloads of the outlier rows or the data without them.  
- 🤖 **Model Creation**: **Auto** picks everything for you: it suggests the column to predict (names like *price* or *churn*, the last column; never IDs, dates or free text), then chooses the columns to learn from, which models to compare (k-nearest neighbours is skipped on big data), how many rows to test on, whether to tune (up to 50,000 rows) and whether to balance rare classes, trains, keeps the best model, and explains each choice. Or set it up yourself: pick a column to predict; classification or regression is detected automatically. Five models (logistic/ridge regression, k-nearest neighbours, decision tree, random forest, gradient boosting) are trained and compared against a baseline on held-back test rows. The best one is kept, optionally tuned with cross-validation. See its scores, a confusion matrix / ROC curve or predicted-vs-actual chart, which columns matter most, and whether it overfits. ID, free-text and near-empty columns, and columns that would give the answer away, are left out by default. Predict one row from a form, with **why this prediction**: a sentence and a chart of how much each value raised or lowered the result compared with a typical row (Shapley values). Predict a whole file (CSV, Excel, JSON or Parquet), and download the predictions or the trained model (joblib).  
- 💾 **Save Your Project**: **Project → Save project** in the sidebar saves everything in one `.automator` file: the data, the quality fixes (still undoable), the filled-in data, your settings in every tab, the dashboard and the model settings. **Open a project** restores it and trains the model again (models aren't stored in the file, so opening one never runs code from it). Data loaded from an API, link or database is saved as a copy; the URL and any keys or passwords are not saved.  
- 📈 **Forecasting**: Pick a date column (real dates, dates written as text, or a year column) and what to forecast (an amount, an average, or the number of rows: orders, visits...), per day, week, month, quarter or year, up to years ahead. Five methods (last value, same period last week/year, recent average, trend line, exponential smoothing with seasonality) each forecast the latest periods from the data before them, and the most accurate one is used. You get a plain-English summary, an 80% range that widens with time, the error on those latest periods, a chart, a table, a CSV download and a dashboard card. Periods only partly in the data (a month that isn't over yet) and stray far-off dates are left out, and said so.  
- 📡 **API Integration**: Load live data from web APIs, and serve your trained models as an API (see below).  
- 🖥️ **Dashboard Export**: Collect charts, statistics, outliers and model results in the Dashboard tab and download them as one interactive HTML file or an Excel workbook (see below).  

---

### **Data Sources**

**Upload a file** in the sidebar:

| Format | Notes |
|---|---|
| CSV, TSV, TXT | Comma, semicolon, tab or pipe delimited; UTF-8 or Latin-1/Windows-1252; `1,234`-style numbers are read as numbers. |
| Excel (`.xlsx`, `.xlsm`, `.xls`) | Choose the **sheet**, or **All sheets, stacked** to combine sheets that share columns (e.g. one sheet per month) into one table with a `sheet` column. The **header row** is found automatically, skipping titles and notes above the table; you can also pick it yourself, or say there is none. |
| JSON, JSON lines | A list of records, records under a key such as `data`, or one record per line. Nested fields become columns like `address.city`. |
| Parquet | Column types (dates, categories) are kept. |
| ZIP | Choose the file inside (CSV, Excel, JSON or Parquet). |
| SQLite (`.db`, `.sqlite`) | Choose a table, or write a read-only SQL query. |

**Link**: paste a share link and the app downloads the file behind it.
- **Google Sheets**: share it as *Anyone with the link can view* (or *File → Share → Publish to web*); every tab can then be chosen like an Excel sheet.
- **Google Drive, Dropbox, OneDrive / SharePoint**: share links that anyone can open are turned into download links automatically.
- **GitHub**: the file's page or its raw link. **S3, web servers**: any direct link to a file.

Links can be refreshed like APIs (below), so a Google Sheet that your team keeps updating can be re-analysed with one click, or automatically.

**Database**: connect to **PostgreSQL**, **MySQL / MariaDB**, **Google BigQuery** or **Snowflake**, with the fields or a connection URL. Pick a table, or write a SQL query (e.g. to join or summarise a large table before loading it). At most 100,000 rows are loaded by default (up to 1,000,000). The connection is **read-only**: only single `SELECT` / `WITH` / `SHOW` / `DESCRIBE` / `EXPLAIN` queries are accepted, the session is opened read-only where the database supports it, and every query is rolled back. Still, use a database user that can only read. Passwords stay in the browser session and are never saved, logged or shown in error messages. BigQuery and Snowflake need extra packages: `pip install -r requirements-warehouses.txt`.

To save connections, add them to `.streamlit/secrets.toml` (keep this file out of git). They appear under **Saved connection**, and their passwords are never sent to the browser:

```toml
[databases.warehouse]
label = "Sales warehouse"
type = "postgresql"        # postgresql, mysql, bigquery or snowflake
host = "db.example.com"
port = 5432
database = "sales"
username = "analyst"
password = "..."
schema = "public"          # optional

[databases.reporting]
label = "Reporting (URL)"
url = "mysql://analyst:...@reports.example.com/shop"
```

**Paste**: copy cells from Excel, Google Sheets or a web page and paste them; CSV text and Markdown tables work too.

Like APIs, links and databases are fetched by the app's server from public addresses only. To reach a database or file on your own machine or network (e.g. `localhost`), start the app with `AUTOMATOR_ALLOW_PRIVATE_URLS=1`; this also allows **SQLite (a file on the server)** as a database type.

---

### **Dashboard Export**

Open the **Dashboard** tab and click **Start with a suggested dashboard** (key figures, a trend over time when there is a date column, histograms, bar charts, a correlation heatmap, missing values and a column summary), or click **Add to dashboard** under any chart, statistics table, outlier result or model in the other tabs. Add key figures, a column summary, a data sample, or text and headings from the **Add** menu.

- **Edit**: rename cards, make them full or half width, reorder or remove them, and add a title and a description (Markdown). The preview on the right shows the dashboard as it will look.
- **Download HTML**: one file with interactive charts (zoom, hover, save as PNG) that opens in any browser without internet, in a light or dark theme. Email it, put it on a shared drive, or print it to PDF from the browser. **Include the data** adds the data as a CSV download inside the file; **Smaller file** loads the chart library from the web instead (about 4.5 MB smaller).
- **Download Excel**: key figures on a summary sheet, then one sheet per card with its tables and chart images (interactive charts are only in the HTML file), and optionally the data.
- **Always current**: cards are drawn from the current data, so the dashboard updates after cleaning, an API or database refresh, or switching between original and cleaned data.
- **Reuse it**: **Layout → Save layout** saves the dashboard's contents as a small JSON file. Load it with next month's file to get the same dashboard in one click; cards whose columns aren't in the new data are left out.

---

### **API Integration**

**Load data from an API.** Click **API** in the sidebar (or on the start page) and enter the endpoint's URL. Any REST API that returns JSON or CSV works: your shop's orders, payments, CRM contacts, a published Google Sheet, weather, finance or public-data APIs. Three keyless examples are built in to try it out (USGS earthquakes, Open-Meteo weather, GitHub issues).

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
│   ├── sources.py          # reading files: Excel sheets, JSON, Parquet, ZIP, SQLite, links, pasted tables
│   ├── databases.py        # read-only database connections (PostgreSQL, MySQL, BigQuery, Snowflake)
│   ├── dashboard.py        # dashboard export: stand-alone HTML file and Excel workbook
│   ├── modeltrainer.py     # model creation: feature plan, training, comparison, prediction, explanations
│   ├── filters.py          # row filters
│   ├── forecaster.py       # forecasting time series
│   ├── pivot.py            # pivot tables
│   ├── quality.py          # data quality report and its fixes
│   ├── insights.py         # findings in plain English (links, group differences, trends...)
│   ├── project.py          # saving and opening .automator project files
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
   pip install -r requirements-warehouses.txt   # optional: BigQuery and Snowflake
   ```

3. Run the app:  
   ```bash
   streamlit run backend/main.py
   ```
   While changing the code, add `--server.fileWatcherType auto` so the app reloads when you save a file. It is off by default because it slows down the first page.

   To make the app start fast, the charting and machine-learning libraries are imported in the background after the first page is shown, instead of before it.

---

### **Future Scope**  
I plan to keep extending The Automator. The ultimate goal is to make data analysis accessible to everyone, regardless of their technical expertise.

---

**NOTE:** This project is in development and the above mentioned features are being added gradually.
