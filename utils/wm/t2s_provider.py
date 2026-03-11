import torch
import typing
import argparse
from .wm_provider import WmProvider
from utils.image_utils import torch_to_PIL
import numpy as np
import pickle

from .t2smark import T2SMark

#argparse all the params to be determined
parser = argparse.ArgumentParser(add_help=False)

parser.add_argument('--key_channel_idx', default=0, type=int, help="where to put the key and not the message")
#no idea where to fix this. default should be fine. parser.add_argument('--fpr', default=1e-6, type=float, help="desired fpr")
parser.add_argument("--message_length",type=int,default=256,help="message length to be encoded.")


class T2SProvider(WmProvider):

    def __init__(self,
                filepath_keys = None,
                 key_channel_idx: int = 0,
                 message_length: int = 256,
                 key_length: int = 16,
                 tau: float = 0.674,
                 offset: int = 0,
                 message = None,
                 **kwargs):
        super().__init__(**kwargs)

        
        #.fpr = fpr

        self.msg_channel_idx = [i for i in range(4) if i != key_channel_idx]
        self.key_channel_idx = key_channel_idx
        #latent size n
        self.individual_latent_shape = (self.num_channels,self.latent_resolution,self.latent_resolution)
        self.latent_bits = self.num_channels * self.latent_resolution**2
        self.message_length = message_length
        self.key_length = key_length

        self.offset = offset
        if message is None:
            from .messages_long import MESSAGES
            self.messages = MESSAGES
        else:
            self.messages = message


        self.t2s_key = T2SMark(m=self.key_length, tau=tau, latent_shape=(1, 64, 64),device=self.device)
        self.t2s_msg = T2SMark(m=self.message_length, tau=tau, latent_shape=(3, 64, 64),device=self.device)
          
        if filepath_keys is None:
          #key gen or load
           self.master_key = torch.randint(0,2,size=(key_length,))
           #self.master_key = self.t2s_key.binlist2int(self.master_key)
        else:
            with open(filepath_keys,"rb") as f:
                self.master_key = pickle.load(f)
            

    def dump_keys(self,filepath):
        with open(filepath,"wb") as f:
            pickle.dump(self.master_key,f)

            
    def get_wm_type(self) -> str:
        return "T2S"

    def get_wm_latents(self, **kwargs) -> typing.Dict[str, any]:
        latents_torch = []
        current_messages = []

        for i in range(self.offset,self.batch_size + self.offset):
             # get the message, key and nonce
            message_bytes = self.messages[i] 
            #ToDo unpack message bits
            message_bits = self.__unpack_bytes(message_bytes)
            message_bits = torch.Tensor(message_bits)
            key = torch.randint(0, 2, (self.key_length,)).to(self.device)

            z_k = self.t2s_key.encode(key, self.master_key)
            z_b = self.t2s_msg.encode(message_bits, key)

            initial_latents = torch.zeros(1, 4, 64, 64).to(self.device)
            initial_latents[:, self.key_channel_idx, :, :] = z_k
            initial_latents[:, self.msg_channel_idx, :, :] = z_b

            ##add to list
            latents_torch.append(initial_latents.squeeze())
            current_messages.append(message_bytes)


        # finalize
        latents_torch = torch.stack(latents_torch, dim=0)
        latents_torch = latents_torch.to(dtype=self.dtype)

        latents_PIL = torch_to_PIL(latents_torch)

        results_dict = {"zT_torch": latents_torch,
                        "zT_PIL": latents_PIL,
                        "zT": latents_PIL,
                        "message_bits_str_list": current_messages
                        }
    
        return results_dict
    
    def get_accuracies(self, latents: typing.Union[torch.Tensor, np.array],**kwargs) -> typing.Dict[str, any]:
        
        accuracies = list()
        messages_recovered=list()

        for i,latent in enumerate(latents):

            reversed_key_channel = latent[ self.key_channel_idx, :, :]
            reversed_msg_channel = latent[ self.msg_channel_idx, :, :]

            reversed_key, norm1_w = self.t2s_key.decode(reversed_key_channel, self.master_key, detection=True)
            reversed_msg = self.t2s_msg.decode(reversed_msg_channel, reversed_key).cpu()

            ori_message = self.messages[i+self.offset]
            bit_acc = self.__calculate_bit_accuracy(ori_message,reversed_msg)

            accuracies.append(bit_acc)
            messages_recovered.append(np.packbits(reversed_msg).tobytes())


        return {
            "accuracies": accuracies,
            "bit_accuracies": accuracies,
            "message_bits_str_list": messages_recovered,
        }
    


    def __calculate_bit_accuracy(self,
                                 db_message: bytes,
                                 extracted_message: np.typing.ArrayLike) -> float:
        """
        Gett bit accuracy between extracted bits and the original message hex

        @param original_message_hex: original message in hex
        @param extracted_message_bits_str: extracted message in bits

        @return: bit accuracy
        """
        db_message = self.__unpack_bytes(db_message)

        # Ensure both binary strings are of the same length, should be the case though.
        min_length = min(len(db_message), len(extracted_message))
        db_message = db_message[:min_length]
        extracted_message = extracted_message[:min_length]
        
        # Calculate bit accuracy
        matching_bits = np.count_nonzero(db_message == extracted_message)
        bit_accuracy = matching_bits / min_length
        
        return bit_accuracy  
    
    def __unpack_bytes(self,bites):
        return np.unpackbits(np.frombuffer(bites, dtype=np.uint8))