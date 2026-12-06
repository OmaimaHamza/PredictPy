import pandas as pd
df = pd.read_csv('final_django_dataset.csv')

# Check how many buggy vs clean files you have
print(df['defect'].value_counts())