#create as db with one table of (nonce,users) with index on nonces
#import sys
#sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import os
import torch
from transformers import AutoFeatureExtractor, AutoModel
from PIL import Image
import chromadb
import tqdm
from Crypto.Random import get_random_bytes

#nonces and messanges
from utils.wm.messages_long import MESSAGES as MESSAGES_LONG
from utils.wm.nonces_2 import NONCES

#pipes
from utils.wm.wm_utils import WmProviders
from utils.prompt_utils import get_huggingface_list

from utils.pipe import pipe_utils
from utils.wm.gs_official_provider import parser as gs_ref_parser
from torch.utils.data import DataLoader, Dataset, IterableDataset
from datasets import load_dataset

import argparse



#dino db layout: metadate: nonce as hex, message as hex
#population procedure: first add 1000 pregenerated images, then add another 9k images from prompts but for nonces / messages



parser = argparse.ArgumentParser(description="populate dino db")
parser.add_argument("--image_folder",type=str,default="./images/GSreference/")
parser.add_argument("--collection_name",type=str,default="images")
parser.add_argument("--dino_model",type=str,default="facebook/dino-vits16")
parser.add_argument("--persist_directory",type=str,default="dinodb_storage")
parser.add_argument("--renewChroma",action=argparse.BooleanOptionalAction,default=False)
parser.add_argument("--image_prefix",type=str,default="img-")
#image generation
parser.add_argument("--image_dataset", type=str, default="file")
parser.add_argument("--max_samples",      type=int,  default=None,                    help="Stop after N samples (useful for testing). Default: full dataset.")
# model
parser.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-2-1-base")
parser.add_argument("--scheduler", type=str, default="DDIM")

# experiments settings
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--resolution", type=int, default=512)
parser.add_argument("--num_inference_steps", type=int, default=50)
parser.add_argument("--num_inversion_steps", type=int, default=50)
parser.add_argument("--guidance_scale", type=float, default=7.5)
parser.add_argument("--experiment",type=str,default="top",choices=["top","misses","random","batch_create"])
parser.add_argument("--filepath",type=str,default="./data/noisy/")



args, unknown_args = parser.parse_known_args()
print(args)
dino_model = args.dino_model 

# 1. Dataset Klasse für paralleles Laden
class ImageFolderDataset(Dataset):
    def __init__(self, folder, image_files, extractor):
        self.folder = folder
        self.image_files = image_files
        self.extractor = extractor

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        try:
            filename = self.image_files[idx]
            path = os.path.join(self.folder, filename)
            image = Image.open(path).convert("RGB")
            inputs = self.extractor(images=image, return_tensors="pt")
            return inputs['pixel_values'].squeeze(0), filename
        except Exception as e:
            print(f"Error loading {self.image_files[idx]}: {e}")
            return None
        
class CocoStreamingDataset(IterableDataset):
    """
    Wraps the HuggingFace streaming COCO dataset as a PyTorch IterableDataset.
    """
    def __init__(self, split, extractor, skip_ids, image_prefix, max_samples=None):
        super().__init__()
        self.split       = split
        self.extractor   = extractor
        self.skip_ids    = skip_ids
        self.image_prefix = image_prefix
        self.max_samples = max_samples

    def __iter__(self):
        ds = load_dataset(
            "detection-datasets/coco",
            split=self.split,
            streaming=True,
            trust_remote_code=True,
        )
        count = 0
        for sample in ds:
            if self.max_samples is not None and count >= self.max_samples:
                break

            image_id = f"{self.image_prefix}{sample['image_id']}"
            if image_id in self.skip_ids:
                continue

            try:
                image = sample["image"].convert("RGB")
                inputs = self.extractor(images=image, return_tensors="pt")
                pixel_values = inputs["pixel_values"].squeeze(0)   # (C, H, W)
                yield pixel_values, image_id
                count += 1
            except Exception as e:
                print(f"  ⚠ Skipping image_id={sample['image_id']}: {e}")



def collate_fn(batch):
    # Filter out None values (failed loads)
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None, []
    pixel_values = torch.stack([item[0] for item in batch])
    filenames = [item[1] for item in batch]
    return pixel_values, filenames

# 2. Setup (Modell auf GPU!)
print("start")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(dino_model).to(device)
extractor = AutoFeatureExtractor.from_pretrained(dino_model)
model.eval()


# 3. Filterung (wie in deinem Code)
print("load images")
client = chromadb.PersistentClient(path=args.persist_directory)
if args.renewChroma:
    client.delete_collection(name=args.collection_name)
collection = client.get_or_create_collection(name=args.collection_name)
existing_ids = set(collection.get()["ids"])


if args.image_dataset == "file":
    image_files = [f for f in os.listdir(args.image_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    new_files = [f for f in image_files if f"{args.image_prefix}{f}" not in existing_ids]

    # 4. DataLoader für Parallelisierung
    dataset = ImageFolderDataset(args.image_folder, new_files, extractor)
    # num_workers nutzt mehrere CPU-Kerne zum Laden/Transformieren
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4,collate_fn=collate_fn)
elif args.image_dataset == "coco":
    print(f"Streaming COCO train split from HuggingFace…")
    dataset   = CocoStreamingDataset(
        split="train",
        extractor=extractor,
        skip_ids=existing_ids,
        image_prefix=args.image_prefix,
        max_samples=args.max_samples,
    )

    # num_workers=0 because IterableDataset + HF streaming doesn't shard automatically.
    # The GPU is the bottleneck here anyway, so this is fine in practice.
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=0,
        collate_fn=collate_fn,
    )
else:
    print("image_dataset unknown. FAiled")
    raise SystemExit

# 5. Batch-Processing & Indexing
batch_vectors = []
batch_ids = []
batch_metadatas = []

with torch.no_grad():
    for pixel_values, filenames in tqdm.tqdm(dataloader):
        pixel_values = pixel_values.to(device)
        outputs = model(pixel_values)
        
        # CLS Token extrahieren & normalisieren
        features = outputs.last_hidden_state[:, 0]
        features = torch.nn.functional.normalize(features, dim=1).cpu().numpy()
        
        for i, filename in enumerate(filenames):
            if args.image_dataset == "file":
                idx_int = int(filename.split(".")[0])
                img_id = args.image_prefix+str(idx_int)
            if args.image_dataset == "coco":
                img_id = filename
            
            batch_vectors.append(features[i].tolist())
            batch_ids.append(img_id)
            batch_metadatas.append({
                "nonce": get_random_bytes(12).hex(),
                "message": get_random_bytes(32).hex()
            })
            
        # In größeren Paketen in ChromaDB schreiben (z.B. alle 128 Bilder)
        if len(batch_ids) >= 128:
            collection.add(
                embeddings=batch_vectors,
                ids=batch_ids,
                metadatas=batch_metadatas,
                documents=batch_ids # Oder Filename
            )
            batch_vectors, batch_ids, batch_metadatas = [], [], []

# Restliche Daten schreiben
if batch_ids:
    collection.add(embeddings=batch_vectors, ids=batch_ids, metadatas=batch_metadatas)
