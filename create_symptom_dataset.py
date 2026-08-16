import pandas as pd
import random
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

def create_realistic_symptom_data(num_samples=1000):
    # Disease symptom probabilities: [itching, rash, skin_peeling, dry_skin, fever, redness]
    disease_probs = {
        'Eczema':             [0.9, 0.9, 0.6, 0.8, 0.1, 0.8],
        'Psoriasis':          [0.7, 0.8, 0.9, 0.9, 0.0, 0.9],
        'Fungal Infection':   [0.9, 0.8, 0.7, 0.4, 0.0, 0.7],
        'Measles':            [0.3, 0.9, 0.1, 0.1, 0.9, 0.8],
        'Contact Dermatitis': [0.8, 0.9, 0.4, 0.5, 0.0, 0.9],
        'Normal / None':      [0.1, 0.1, 0.0, 0.3, 0.0, 0.1]
    }
    
    data = []
    features = ['itching', 'rash', 'skin_peeling', 'dry_skin', 'fever', 'redness']
    
    for _ in range(num_samples):
        disease = random.choice(list(disease_probs.keys()))
        probs = disease_probs[disease]
        
        row = []
        for p in probs:
            # Coin flip based on probability
            val = 1 if random.random() < p else 0
            row.append(val)
        
        row.append(disease)
        data.append(row)
        
    df = pd.DataFrame(data, columns=features + ['disease'])
    
    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path = os.path.join(DATA_DIR, 'dataset.csv')
    df.to_csv(csv_path, index=False)
    print(f"Created realistic symptom dataset with {num_samples} samples at {csv_path}")

if __name__ == '__main__':
    create_realistic_symptom_data(1000)
