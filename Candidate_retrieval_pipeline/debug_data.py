from datasets import load_dataset

def debug_datasets():
    print("Loading datasets...")
    abstracts_ds = load_dataset("pwc-archive/papers-with-abstracts", split="train")
    evals_ds = load_dataset("pwc-archive/evaluation-tables", split="train")

    print("\n--- ABSTRACTS DATASET ---")
    print("Keys available:", list(abstracts_ds[0].keys()))
    print("First record 'paper_url':", abstracts_ds[0].get('paper_url'))

    print("\n--- EVALUATION DATASET ---")
    print("Keys available:", list(evals_ds[0].keys()))
    print("First record 'paper_url':", evals_ds[0].get('paper_url'))

if __name__ == "__main__":
    debug_datasets()