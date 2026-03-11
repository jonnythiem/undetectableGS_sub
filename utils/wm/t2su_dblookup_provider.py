from .t2su_provider import T2SUProvider
import argparse
import typing
import torch
import numpy as np
from scipy.stats import binom

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--db_path",type=str,default="./nonceANDmessage.db")


class T2SUDBLookupProvider(T2SUProvider):
    def __init__(self,
                db_path: str = "nonceANDmessage.db",

                 **kwargs):
        super().__init__(**kwargs)
        from .nonce_sql_db import NonceMessageDB
        self.nonce_db = NonceMessageDB(db_path=db_path)
        self.nonce_db.open_connection()

    def get_wm_type(self):
        return "T2SUDBLookup"
    

    def get_accuracies(self, latents: typing.Union[torch.Tensor, np.array],**kwargs) -> typing.Dict[str, any]:
        
        accuracies = list()
        messages_recovered=list()

        for i,latent in enumerate(latents):

            perfect_message = 0
            perfect_acc = 0
            for nonce, corresponding_message in self.nonce_db.iterate_all():

                reversed_message = self.decode(latent,nonce)
                
                bit_acc = self._calculate_bit_accuracy(corresponding_message,reversed_message)
                if bit_acc > self.bit_accuracy_threshold:
                    perfect_acc = bit_acc
                    perfect_message = corresponding_message    
                    break


            accuracies.append(perfect_acc)
            messages_recovered.append(perfect_message)


        return {
            "accuracies": accuracies,
            "bit_accuracies": accuracies,
            "message_bits_str_list": messages_recovered,
        }
    
