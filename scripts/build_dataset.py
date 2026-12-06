import pandas as pd
import os
import glob
import zipfile
from radon.complexity import cc_visit
from radon.raw import analyze

# --- CONFIGURATION ---
FILE_LEVEL_DIR = "./file_level"    
SOURCE_CODE_DIR = "./source_code"  
OUTPUT_CSV = "final_django_dataset.csv"

all_data = []

# 1. Loop through every CSV in the file_level folder
for csv_path in glob.glob(os.path.join(FILE_LEVEL_DIR, "*.csv")):
    version = os.path.basename(csv_path).replace(".csv", "") # e.g., "1.0"
    print(f"Processing version {version}...")
    
    # Read the labels
    df_labels = pd.read_csv(csv_path)
    
    # Path to the zipped source code for this version
    # Assuming the zip file is named exactly like the version (e.g., 1.0.zip)
    zip_path = os.path.join(SOURCE_CODE_DIR, f"{version}.zip")
    
    if not os.path.exists(zip_path):
        print(f"Warning: Zip file for version {version} not found at {zip_path}. Skipping.")
        continue

    # Open the zip file for this version
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Get a list of all files in the zip
        zip_file_list = z.namelist()
        
        for index, row in df_labels.iterrows():
            file_path = row['filepath']
            label = row['label'] 
            
            # The zip file usually has a root folder inside (e.g., "django-1.0/django/db/models.py")
            # We need to find the exact match inside the zip's namelist
            # We look for a file in the zip that ends with our target filepath
            matched_zip_files = [f for f in zip_file_list if f.endswith(file_path)]
            
            loc = 0
            complexity = 0
            functions = 0
            classes = 0
            
            if matched_zip_files:
                target_in_zip = matched_zip_files[0]
                try:
                    # Read the file directly from the zip into memory
                    with z.open(target_in_zip) as f:
                        source_code = f.read().decode('utf-8')
                        
                    # --- EXTRACT METRICS ---
                    raw_metrics = analyze(source_code)
                    loc = raw_metrics.loc
                    
                    blocks = cc_visit(source_code)
                    complexity = sum([block.complexity for block in blocks])
                    functions = len([b for b in blocks if b.letter == 'F'])
                    classes = len([b for b in blocks if b.letter == 'C'])
                    
                except Exception as e:
                    # Skip files that have encoding errors or syntax errors
                    pass
            
            all_data.append({
                'version': version,
                'filepath': file_path,
                'loc': loc,
                'complexity': complexity,
                'functions': functions,
                'classes': classes,
                'defect': 1 if label == 'buggy' else 0 
            })

# 3. Save to final CSV
final_df = pd.DataFrame(all_data)
final_df.to_csv(OUTPUT_CSV, index=False)
print(f"Done! Saved {len(final_df)} rows to {OUTPUT_CSV}")