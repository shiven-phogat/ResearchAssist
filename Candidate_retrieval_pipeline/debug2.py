from datasets import load_dataset

def pinpoint_mismatch():
    print("Loading datasets...")
    abstracts_ds = load_dataset("pwc-archive/papers-with-abstracts", split="train")
    evals_ds = load_dataset("pwc-archive/evaluation-tables", split="train")

    print("\n--- SAMPLE ABSTRACT URL ---")
    print(abstracts_ds[0].get('paper_url'))

    print("\n--- SAMPLE EVALUATION SOTA ROW ---")
    # Dig into the first task that has a dataset and a SOTA row
    for task in evals_ds:
        for dataset in task.get('datasets', []):
            sota = dataset.get('sota', {})
            rows = sota.get('rows', [])
            if rows:
                print("Keys in a SOTA row:", list(rows[0].keys()))
                print("Paper identifier in SOTA row (paper_url):", rows[0].get('paper_url', 'KEY NOT FOUND'))
                print("Paper identifier in SOTA row (paper_title):", rows[0].get('paper_title', 'KEY NOT FOUND'))
                return

if __name__ == "__main__":
    pinpoint_mismatch()