import json
import os
import re
from tqdm import tqdm
from datasets import load_dataset

def normalize_title(title):
    """Strips punctuation, spaces, and casing to create a robust matching key."""
    if not title:
        return ""
    return re.sub(r'[^a-z0-9]', '', str(title).lower())

def fetch_and_merge_pwc_data(output_path):
    print("Downloading 'papers-with-abstracts' from Hugging Face...")
    abstracts_ds = load_dataset("pwc-archive/papers-with-abstracts", split="train")
    
    print("Structuring paper data by normalized title...")
    papers_dict = {}
    for paper in tqdm(abstracts_ds, desc="Processing Abstracts"):
        raw_title = paper.get('title')
        norm_title = normalize_title(raw_title)
        
        # Use the normalized title as the dictionary key instead of the URL
        if norm_title:
            papers_dict[norm_title] = {
                'paper_url': paper.get('paper_url', ''), 
                'title': raw_title,
                'abstract': paper.get('abstract', ''),
                # FORCE STRING CONVERSION HERE
                'date': str(paper.get('date', '')), 
                'tasks': [] 
            }

    print("Downloading 'evaluation-tables' from Hugging Face...")
    evals_ds = load_dataset("pwc-archive/evaluation-tables", split="train")

    print("Mapping models, datasets, and metrics to papers...")
    for task_entry in tqdm(evals_ds, desc="Merging Edges"):
        task_name = task_entry.get('task', 'Unknown Task')
        
        for dataset_entry in task_entry.get('datasets', []):
            dataset_name = dataset_entry.get('dataset', 'Unknown Dataset')
            sota = dataset_entry.get('sota', {})
            
            for row in sota.get('rows', []):
                # Grab the title from the evaluation row and normalize it
                eval_title = row.get('paper_title')
                norm_eval_title = normalize_title(eval_title)
                
                # Check if this normalized title exists in our abstracts dictionary
                if norm_eval_title and norm_eval_title in papers_dict:
                    model_name = row.get('model_name', 'Unknown Model')
                    metrics = row.get('metrics', {})
                    
                    papers_dict[norm_eval_title]['tasks'].append({
                        'task_name': task_name,
                        'dataset_name': dataset_name,
                        'model_name': model_name,
                        'metrics': metrics
                    })

    # Clean up: Only keep papers that successfully merged methodology edges
    merged_data = [p for p in papers_dict.values() if len(p['tasks']) > 0]

    print(f"\nSuccess! Saving {len(merged_data)} fully mapped papers to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2)
    print("Data is now ready for PostgreSQL Ingestion.")

if __name__ == "__main__":
    OUTPUT_FILE = 'assets/merged_pwc_data.json'
    fetch_and_merge_pwc_data(OUTPUT_FILE)