import json
import torch
import torch.nn as nn
import random
from transformers import AutoTokenizer, AutoModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from models import Paper

# Check for Apple Silicon GPU (MPS) or default to CPU
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

# --- 1. Define the GAN Architecture ---
class Generator(nn.Module):
    def __init__(self, emb_dim=768, noise_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim + noise_dim, 512),
            nn.ReLU(),
            nn.Linear(512, emb_dim)
        )
        
    def forward(self, query_emb, noise):
        x = torch.cat([query_emb, noise], dim=1)
        return self.net(x)

class Discriminator(nn.Module):
    def __init__(self, emb_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim * 2, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )
        
    def forward(self, query_emb, candidate_emb):
        x = torch.cat([query_emb, candidate_emb], dim=1)
        return self.net(x)

# --- 2. The Adversarial Training Script ---
def mine_hard_negatives(output_path='assets/reranker_gan_train_data.json'):
    print(f"Using device: {device}")
    
    print("Loading SciBERT to create Latent Embeddings...")
    tokenizer = AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased')
    scibert = AutoModel.from_pretrained('allenai/scibert_scivocab_uncased').to(device)
    scibert.eval()
    
    # DB Setup
    engine = create_engine("postgresql://recsys_user:securepassword@localhost:5432/recsys_db")
    session = SessionLocal = sessionmaker(bind=engine)()
    
    print("Fetching valid papers...")
    papers = session.query(Paper).filter(Paper.abstract != None).limit(2000).all() 
    
    valid_data = []
    unique_methodologies = []
    
    for p in papers:
        if p.models and p.datasets and len(p.abstract) > 50:
            m_str = f"Models: {', '.join([m.name for m in p.models])}. Datasets: {', '.join([d.name for d in p.datasets])}."
            valid_data.append({"query": p.abstract, "pos": m_str})
            if m_str not in unique_methodologies:
                unique_methodologies.append(m_str)

    print(f"Found {len(valid_data)} training pairs. Embedding text into latent space...")
    
    # Helper function to get mean-pooled embeddings
    def get_embedding(text):
        inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = scibert(**inputs)
        return outputs.last_hidden_state.mean(dim=1) 

    # Pre-compute all methodology embeddings to search later
    print("Pre-computing methodology bank...")
    methodology_bank_embs = torch.cat([get_embedding(m) for m in unique_methodologies])

    # Initialize GAN
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    
    # Make the Discriminator learn slower than the Generator
    opt_G = torch.optim.Adam(generator.parameters(), lr=0.001)
    opt_D = torch.optim.Adam(discriminator.parameters(), lr=0.0001) 
    criterion = nn.BCELoss()
    
    print("\nTraining GAN in Latent Space...")
    
    max_epochs = 50 
    # --- Updated bounds for Early Stopping ---
    target_lower_bound = 0.57 
    target_upper_bound = 0.65 
    
    training_subset = valid_data[:500]
    num_items = len(training_subset)
    
    if num_items == 0:
        print("Error: No valid training data found. Exiting.")
        return

    for epoch in range(max_epochs):
        total_d_loss = 0
        total_g_loss = 0
        total_fake_pred = 0 
        
        for item in training_subset: 
            q_emb = get_embedding(item['query'])
            pos_emb = get_embedding(item['pos'])
            
            # 1. Train Discriminator
            opt_D.zero_grad()
            
            # Real pairs -> 0.9 (Label Smoothing instead of 1.0)
            real_pred = discriminator(q_emb, pos_emb)
            d_loss_real = criterion(real_pred, torch.full_like(real_pred, 0.9))
            
            # Fake pairs -> 0.1 (Label Smoothing instead of 0.0)
            noise = torch.randn(1, 128).to(device)
            fake_emb = generator(q_emb, noise).detach()
            fake_pred = discriminator(q_emb, fake_emb)
            d_loss_fake = criterion(fake_pred, torch.full_like(fake_pred, 0.1))
            
            d_loss = (d_loss_real + d_loss_fake) / 2
            d_loss.backward()
            opt_D.step()
            
            total_fake_pred += fake_pred.item()
            
            # 2. Train Generator (Trick the Discriminator -> 0.9)
            opt_G.zero_grad()
            noise = torch.randn(1, 128).to(device)
            fake_emb_for_G = generator(q_emb, noise)
            g_pred = discriminator(q_emb, fake_emb_for_G)
            
            # Generator aims for 0.9 to match the smoothed real labels
            g_loss = criterion(g_pred, torch.full_like(g_pred, 0.9))
            g_loss.backward()
            opt_G.step()
            
            total_d_loss += d_loss.item()
            total_g_loss += g_loss.item()
            
        avg_fake_pred = total_fake_pred / num_items
        prob_is_fake = 1.0 - avg_fake_pred 
        
        print(f"Epoch {epoch+1} | D_Loss: {total_d_loss/num_items:.4f} | G_Loss: {total_g_loss/num_items:.4f} | D(Fake) Confidence: {prob_is_fake:.2%}")

        # --- REVISED EARLY STOPPING TRIGGER ---
        # Stop only when confidence is strictly > 57% and < 65%
        if target_lower_bound < prob_is_fake < target_upper_bound:
            print(f"\n🛑 Early Stopping Triggered at Epoch {epoch+1}!")
            print(f"Discriminator confidence ({prob_is_fake:.2%}) has entered the target zone (> 57% and < 65%).")
            break

    print("\nGenerating Ultra-Hard Negatives...")
    new_training_dataset = []
    
    for item in valid_data:
        q_emb = get_embedding(item['query'])
        noise = torch.randn(1, 128).to(device)
        
        fake_emb = generator(q_emb, noise).detach()
        
        distances = torch.nn.functional.cosine_similarity(fake_emb, methodology_bank_embs)
        closest_idx = torch.argmax(distances).item()
        hard_negative_str = unique_methodologies[closest_idx]
        
        if hard_negative_str == item['pos']:
            continue
            
        new_training_dataset.append({
            "query": item['query'],
            "candidate": item['pos'],
            "label": 1
        })
        new_training_dataset.append({
            "query": item['query'],
            "candidate": hard_negative_str,
            "label": 0
        })
        
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_training_dataset, f, indent=2)
        
    print(f"\n✅ Adversarial Dataset synthesized and saved to {output_path}")

if __name__ == "__main__":
    mine_hard_negatives()