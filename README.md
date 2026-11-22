# PredictPy: AI-Powered Bug Predictor for Python

![alt text](image.png)

## Project Overview
**PredictPy** is an intelligent, full-stack web application designed to predict the likelihood of defects (bugs) in Python source code. By leveraging static code analysis and a Machine Learning model trained on real-world data, the tool allows developers to upload a single Python file or analyze an entire GitHub repository to identify high-risk, complex files before they reach production.

This project was developed as a university mini-project, transitioning from a baseline synthetic prototype to a fully validated pipeline.

## Key Features
*   **Single File Prediction:** Drag and drop a `.py` file to instantly extract metrics (LOC, Complexity, Functions, Classes) and receive a Buggy/Clean prediction with a risk probability score.
*   **GitHub Repository Analysis:** Input a public GitHub URL. The backend securely clones the repository, scans all `.py` files, and returns a sorted table of the riskiest files.
*   **Model Evaluation Dashboard:** A dynamic frontend section that displays real-time evaluation metrics (Accuracy, Recall, ROC-AUC, and Confusion Matrix) loaded directly from the backend's evaluation script.
*   **Secure by Design:** The application uses Python's `ast` and `radon` libraries for static analysis. **Uploaded code is NEVER executed on the server**, ensuring complete security against malicious payloads.

---

## Machine Learning Pipeline & Validation
The core of PredictPy is a **Random Forest Classifier** trained on the **DjangoDefects** dataset (a real-world, SZZ-labeled benchmark of 20,442 file instances from 24 Django releases).

1.  **Data Extraction:** We processed the raw Django source code across 24 releases, using the `radon` library to extract 4 features: *Lines of Code, Cyclomatic Complexity, Function Count, and Class Count*.
2.  **Handling Imbalance:** The dataset contained 71.6% clean files and 28.4% buggy files. We applied **SMOTE** (Synthetic Minority Over-sampling Technique) to the training set to ensure the model treats both classes equally.
3.  **Performance:** The final model achieved:
    *   **ROC-AUC Score: 0.930**
    *   **Recall (Buggy): 84.9%** (Successfully catching 85% of real bugs).
    *   **Accuracy: 85.9%**

**Cross-Project Validation:**
To prove the model generalizes beyond Django, we tested it against the `psf/requests` GitHub repository. The model analyzed 37 files, correctly flagging the most mathematically complex core files (`sessions.py`, `models.py`) as high risk, while keeping simple utility files clean. We also validated it against known historical bugs from the **BugsInPy** dataset.

---

## Repository Architecture
```text
bug_predictor/
│
├── .github/workflows/            # CI/CD pipelines (Jihane)
├── data/
│   ├── raw/                      # Original Django zips (Oumaima)
│   └── processed/                # final_django_dataset.csv (Oumaima)
├── docs/                         # LaTeX report, UMLs, metrics.json (Jihane)
├── frontend/                     
│   ├── index.html                # Single-page UI (Jihane)
│   └── metrics.json              # Dynamic model metrics (Doaa)
├── models/                       
│   └── django_bug_predictor_v1.pkl # Trained Random Forest model (Doaa)
├── scripts/                      # Standalone ML & Data scripts
│   ├── build_dataset.py          # Extracts features from zips (Oumaima)
│   ├── train_model.py            # Trains the model in Kaggle (Doaa)
│   ├── calculate_buggy_rows      (oumaima)
│   └── generate_metrics.py       # Exports evaluation metrics to JSON (Doaa)

├── tests/                        # Pytest unit tests (Hajar)
│   ├── test_model.py             # Standalone file testing script (Hajar)
│   └── test_repo.py              # Standalone repo testing script (Hajar)
├── app.py                        # Flask REST API (Hajar)
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Team Roles & Contributions (Agile)

This project was developed using an Agile Feature Branch workflow. Here is the detailed breakdown of each member's ownership:

### 1. Oumaïma (Scrum Master / Data Engineer)
*   **Agile:** Organized the GitHub Project Board, led daily stand-ups, and ensured the team met the deadline.
*   **Data Pipeline:** Downloaded the real-world DjangoDefects dataset (`file_level` and `source_code`). 
*   **Feature Engineering:** Authored `build_dataset.py`, which cleverly parsed zipped Django repositories in-memory using `radon` to extract metrics and merge them with real bug labels.

### 2. Doaa (Product Owner / ML Engineer)
*   **Product Vision:** Defined the project scope and prioritized the feature backlog.
*   **Model Training:** Trained the Random Forest classifier in Kaggle. Applied **SMOTE** to fix the severe class imbalance.
*   **Evaluation:** Authored `generate_metrics.py` to output the Confusion Matrix, ROC-AUC, and Recall to `metrics.json`, proving the model's 0.93 ROC-AUC score.

### 3. Hajar (Git Master / Backend Developer)
*   **Git Management:** Enforced branch protection rules, reviewed Pull Requests, and resolved merge conflicts.
*   **Backend API:** Built the robust Flask `app.py`. Implemented secure file parsing (no code execution), input validation (anti-SSRF for Git URLs), and temporary directory cleanup for cloned repos.
*   **Testing:** Wrote Pytest unit tests to ensure invalid Python files return clean error messages rather than crashing the server.

### 4. Jihane (QA / DevOps / Frontend)
*   **Frontend UI:** Built the sleek, responsive single-page interface using plain HTML/CSS/JS.
*   **Integration:** Connected the frontend fetch requests to Hajar's Flask endpoints.
*   **Documentation & QA:** Assembled the LaTeX report, created the UML diagrams, and set up GitHub Actions for continuous integration.

---

## How to Run Locally

**1. Clone the repository and install dependencies:**
```bash
git clone https://github.com/--/bug_predictor.git
cd bug_predictor
pip install -r requirements.txt
```

**2. Start the Flask server:**
```bash
python app.py
```

**3. Open the application:**
Go to `http://localhost:5000` in your web browser.

---
