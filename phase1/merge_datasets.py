import json

def merge_training_data(
    original_path='assets/reranker_train_data.json', 
    gan_path='assets/reranker_gan_train_data.json',
    output_path='assets/reranker_merged_train_data.json'
):
    print("Loading original training data...")
    with open(original_path, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
        
    print("Loading GAN-generated hard negatives...")
    with open(gan_path, 'r', encoding='utf-8') as f:
        gan_data = json.load(f)
        
    # Combine the lists
    combined_data = original_data + gan_data
    
    # Remove exact duplicates using a set operation
    # (Converting dicts to string-tuples to hash them)
    seen = set()
    unique_data = []
    
    for item in combined_data:
        # Create a unique signature for each row
        signature = f"{item['query']}||{item['candidate']}||{item['label']}"
        if signature not in seen:
            seen.add(signature)
            unique_data.append(item)
            
    print(f"\nOriginal records : {len(original_data)}")
    print(f"GAN records      : {len(gan_data)}")
    print(f"Total Combined   : {len(unique_data)} (After deduplication)")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(unique_data, f, indent=2)
        
    print(f"\n✅ Merged dataset saved successfully to {output_path}")

if __name__ == "__main__":
    merge_training_data()