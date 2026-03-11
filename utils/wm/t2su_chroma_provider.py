from .t2su_provider import T2SUProvider
import argparse
import typing
import torch
import numpy as np

import chromadb
from transformers import AutoFeatureExtractor, AutoModel
from PIL import Image

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--collection_name",type=str,default="images")
parser.add_argument("--dino_model",type=str,default="facebook/dino-vits16")
parser.add_argument("--persist_directory",type=str,default="dinodb_storage")
parser.add_argument("--topkretrieval",type=int,default=100)

class T2SUChromaProvider(T2SUProvider):
    def __init__(self,
                    dino_model="facebook/dino-vits16", 
                    persist_directory="dinodb_storage",
                    collection_name="images",
                    topkretrieval = 50,
                    **kwargs):
        super().__init__(**kwargs)


        self.topkretrieval = topkretrieval
        #init dino db
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)
        #print("number of items in collection",len(self.collection.get()["ids"]))
        self.extractor = AutoFeatureExtractor.from_pretrained(dino_model)
        self.model = AutoModel.from_pretrained(dino_model).to(self.device)
        self.model.eval()

    def get_wm_type(self):
        return "T2SUChroma"
    
    def __extract_dino_features(self,image:Image):
        inputs = self.extractor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            features = outputs.last_hidden_state[:, 0]  # CLS token
            features = torch.nn.functional.normalize(features, dim=1)
        return features.squeeze().cpu().numpy()  # (384,)
    
    def get_accuracies(self, latents: typing.Union[torch.Tensor, np.array],images: Image) -> typing.Dict[str, any]:
        rtn_accuracies = list()
        rtn_messages = list()
        rtn_ranks = list()
        rtn_debug_ids = list()
        for latent,image in zip(latents,images):
            #sort images by dino
            dinorep = self.__extract_dino_features(image)
            dinoresults = self.collection.query(
                query_embeddings=[dinorep.tolist()],
                n_results=self.topkretrieval
            )
            debug_ids = []

            BEST_MATCH = False
            last_acc = 0
            last_mes = None
            last_rank = 0
            for rank, (id, metadata) in enumerate(zip(dinoresults["ids"][0], dinoresults["metadatas"][0])):
                hex_data = metadata.get('nonce', '')
                debug_ids.append(id)
                nonce_bytes = bytes.fromhex(hex_data) if hex_data else None
                hex_data = metadata.get('message', '')
                message_bytes = bytes.fromhex(hex_data) if hex_data else None
                #verify nonce
                messageretrieved = self.decode(latent,nonce_bytes)
                acc = self._calculate_bit_accuracy(message_bytes,messageretrieved)
                #break if found
                if BEST_MATCH and acc > last_acc:#self.bit_accuracy_threshold:
                    last_acc = acc
                    last_mes = messageretrieved
                    last_rank = rank
                if (not BEST_MATCH) and acc > self.bit_accuracy_threshold:
                    last_acc = acc
                    last_mes = messageretrieved
                    last_rank = rank
                    break
            rtn_debug_ids.append(debug_ids)
            rtn_accuracies.append(last_acc)
            rtn_messages.append(last_mes)
            rtn_ranks.append(last_rank)
                #    break

        return {
            "accuracies": rtn_accuracies,
            "bit_accuracies": rtn_accuracies,
            "message_bits_str_list": rtn_messages,
            "ranks":rtn_ranks,
            "debug_ids":rtn_debug_ids
        }


    
