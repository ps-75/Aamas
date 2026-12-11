import os
import glob
import gc
import torch
import pandas as pd
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import torch.nn.functional as F

OUTPUT_BASE = "extracted_features"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "openai/clip-vit-large-patch14"

print(f"Using device: {DEVICE}")

def load_clip_model():
    print(f"Loading CLIP model: {MODEL_ID}...")
    model = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model.eval()
    return model, processor

def extract_features_for_df(df, model, processor, batch_size=16):
    all_v_tokens = []
    all_t_tokens = []
    all_t_masks = []
    all_pooled = []
    all_log_prices = []
    all_ids = []

    for i in range(0, len(df), batch_size):
        batch_df = df.iloc[i : i + batch_size]
        
        batch_images = []
        batch_texts = []
        batch_prices = []
        batch_id_list = []
        
        for _, row in batch_df.iterrows():
            img_path = row["image_path"]
            title = str(row["title"])
            desc = str(row["description"])
            price = float(row["clean_price"])
            item_id = str(row["id"])
            
            prompt = f"Product: {title}. Details: {desc[:200]}"
            
            try:
                with Image.open(img_path) as img:
                    img_rgb = img.convert("RGB")
                    batch_images.append(img_rgb)
                batch_texts.append(prompt)
                batch_prices.append(np.log(price))
                batch_id_list.append(item_id)
            except Exception as e:
                print(f"Warning: failed reading image {img_path}: {e}")
                continue
                
        if not batch_images:
            continue
            
        inputs = processor(
            text=batch_texts,
            images=batch_images,
            return_tensors="pt",
            padding="max_length",
            max_length=32,
            truncation=True
        ).to(DEVICE)
        
        with torch.no_grad():
            vision_out = model.vision_model(pixel_values=inputs.pixel_values)
            v_hidden = vision_out.last_hidden_state
            v_proj = model.visual_projection(v_hidden)
            
            spatial_patches = v_proj[:, 1:, :]  # [B, 256, 768]
            B = spatial_patches.shape[0]
            spatial_grid = spatial_patches.view(B, 16, 16, 768).permute(0, 3, 1, 2)
            pooled_grid = F.adaptive_avg_pool2d(spatial_grid, (7, 7))
            v_49 = pooled_grid.permute(0, 2, 3, 1).reshape(B, 49, 768)  # [B, 49, 768]
            
            text_out = model.text_model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask
            )
            t_hidden = text_out.last_hidden_state
            t_proj = model.text_projection(t_hidden)
            t_mask = inputs.attention_mask.bool()
            
            pooled_img = model.visual_projection(vision_out.pooler_output)
            pooled_txt = model.text_projection(text_out.pooler_output)
            pooled_img = pooled_img / pooled_img.norm(dim=-1, keepdim=True)
            pooled_txt = pooled_txt / pooled_txt.norm(dim=-1, keepdim=True)
            pooled_1536 = torch.cat([pooled_img, pooled_txt], dim=1)

        all_v_tokens.append(v_49.cpu())
        all_t_tokens.append(t_proj.cpu())
        all_t_masks.append(t_mask.cpu())
        all_pooled.append(pooled_1536.cpu())
        all_log_prices.extend(batch_prices)
        all_ids.extend(batch_id_list)

    if not all_v_tokens:
        return None

    return {
        "visual_patch_tokens": torch.cat(all_v_tokens, dim=0),
        "text_word_tokens": torch.cat(all_t_tokens, dim=0),
        "text_attention_masks": torch.cat(all_t_masks, dim=0),
        "embeddings": torch.cat(all_pooled, dim=0),
        "log_prices": torch.tensor(all_log_prices, dtype=torch.float32),
        "ids": all_ids
    }

def process_category(cat_name, model, processor):
    print(f"\nProcessing category: {cat_name}...")
    for split in ["train", "val", "calib", "test"]:
        csv_file = os.path.join("dataset_splits", split, f"{cat_name}.csv")
        if not os.path.exists(csv_file):
            continue
        out_dir = os.path.join(OUTPUT_BASE, split)
        os.makedirs(out_dir, exist_ok=True)
        out_pt = os.path.join(out_dir, f"{cat_name}.pt")
        
        if os.path.exists(out_pt) and os.path.getsize(out_pt) > 1024:
            print(f"  [{split:<5}] Already exists: {out_pt} (skipping)")
            continue
            
        df = pd.read_csv(csv_file)
        feat_dict = extract_features_for_df(df, model, processor, batch_size=8 if DEVICE == "cpu" else 32)
        if feat_dict is not None:
            tmp_pt = out_pt + ".tmp"
            torch.save(feat_dict, tmp_pt)
            os.replace(tmp_pt, out_pt)
            print(f"  [{split:<5}] Saved {out_pt} ({len(feat_dict['log_prices'])} samples)")
            del feat_dict
            gc.collect()

if __name__ == "__main__":
    model, processor = load_clip_model()
    categories = [
        "cycle", "cars", "printer", "bikes", "books", "flat", 
        "fridges", "tv", "washingmachine", "games_entertainment", "mobiles", "laptop"
    ]
    for cat in categories:
        process_category(cat, model, processor)
    print("\nFeature extraction completed successfully!")
