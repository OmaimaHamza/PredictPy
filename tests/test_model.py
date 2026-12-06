import joblib
import pandas as pd
from radon.complexity import cc_visit
from radon.raw import analyze

# 1. Load the trained model
model_path = 'django_bug_predictor_v1.pkl'
print(f"Loading model from {model_path}...")
model = joblib.load(model_path)

def extract_features(file_path):
    """Reads a Python file and extracts the 4 metrics"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            source_code = f.read()
            
        # Extract metrics exactly like Oumaima's script
        raw_metrics = analyze(source_code)
        loc = raw_metrics.loc
        
        blocks = cc_visit(source_code)
        complexity = sum([b.complexity for b in blocks])
        functions = len([b for b in blocks if b.letter == 'F'])
        classes = len([b for b in blocks if b.letter == 'C'])
        
        return loc, complexity, functions, classes
        
    except Exception as e:
        print(f"Error reading file: {e}")
        return None

def test_file(file_path):
    print(f"\n--- Testing file: {file_path} ---")
    
    # Extract the features
    features = extract_features(file_path)
    if not features:
        return
    
    loc, complexity, functions, classes = features
    print(f"Extracted Metrics -> LOC: {loc}, Complexity: {complexity}, Functions: {functions}, Classes: {classes}")
    
    # The model expects a 2D array/dataframe with the exact columns it was trained on
    # The order MUST match the training data: ['loc', 'complexity', 'functions', 'classes']
    input_data = pd.DataFrame([[loc, complexity, functions, classes]], 
                              columns=['loc', 'complexity', 'functions', 'classes'])
    
    # Make the prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] # Probability of class 1 (Buggy)
    
    # Output the result
    if prediction == 1:
        print(f"PREDICTION: BUGGY (Risk Score: {probability:.2f})")
    else:
        print(f"PREDICTION: CLEAN (Risk Score: {probability:.2f})")


FILE_TO_TEST = "test_model.py" 

test_file(FILE_TO_TEST)