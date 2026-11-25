import os
import joblib
import pandas as pd
import subprocess
from radon.complexity import cc_visit
from radon.raw import analyze

# 1. Load the model
model = joblib.load('django_bug_predictor_v1.pkl')

def extract_features(file_path):
    """Extracts the 4 metrics from a Python file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            source_code = f.read()
            
        raw_metrics = analyze(source_code)
        loc = raw_metrics.loc
        
        blocks = cc_visit(source_code)
        complexity = sum([b.complexity for b in blocks])
        functions = len([b for b in blocks if b.letter == 'F'])
        classes = len([b for b in blocks if b.letter == 'C'])
        
        return loc, complexity, functions, classes
    except Exception:
        return None # Skip files with encoding/syntax errors

def clone_repo(repo_url, target_dir):
    """Clones a GitHub repo to a local directory."""
    if not os.path.exists(target_dir):
        print(f"Cloning {repo_url}...")
        subprocess.run(["git", "clone", "--depth", "1", repo_url, target_dir], check=True)
    else:
        print(f"Repo already exists at {target_dir}")

def analyze_repo(target_dir):
    """Scans the cloned repo, predicts bugs for every Python file."""
    print(f"\n--- Analyzing Repository: {target_dir} ---\n")
    
    results = []
    # Walk through all directories in the cloned repo
    for root, dirs, files in os.walk(target_dir):
        # Skip hidden folders like .git
        if '.git' in root:
            continue
            
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                features = extract_features(file_path)
                
                if features:
                    loc, complexity, functions, classes = features
                    
                    # Predict
                    input_data = pd.DataFrame([[loc, complexity, functions, classes]], 
                                              columns=['loc', 'complexity', 'functions', 'classes'])
                    prediction = model.predict(input_data)[0]
                    probability = model.predict_proba(input_data)[0][1]
                    
                    results.append({
                        'file': file_path,
                        'prediction': 'BUGGY' if prediction == 1 else 'CLEAN',
                        'risk_score': round(probability, 2),
                        'loc': loc,
                        'complexity': complexity
                    })
    
    # Sort results so the most buggy files are at the top
    results.sort(key=lambda x: x['risk_score'], reverse=True)
    
    # Print the top 10 riskiest files
    print(" TOP 10 HIGH-RISK FILES ")
    print(f"{'File Path':<60} | {'Risk':<5} | {'LOC':<5} | {'Complexity'}")
    print("-" * 90)
    for r in results[:10]:
        print(f"{r['file'][:58]:<60} | {r['risk_score']:<5} | {r['loc']:<5} | {r['complexity']}")
        
    buggy_count = sum(1 for r in results if r['prediction'] == 'BUGGY')
    print(f"\nTotal Python files analyzed: {len(results)}")
    print(f"Total files flagged as BUGGY: {buggy_count}")


REPO_URL = "https://github.com/psf/requests.git" 
# 2. Choose where to save it locally
TARGET_DIR = "./cloned_repos/requests"

clone_repo(REPO_URL, TARGET_DIR)
analyze_repo(TARGET_DIR)