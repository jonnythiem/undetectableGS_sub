import torch
from functools import reduce
from scipy.stats import norm
import typing
import argparse
from .wm_provider import WmProvider
from utils.image_utils import torch_to_PIL
import numpy as np
from Crypto.Cipher import ChaCha20

from .gs_official_provider import GsReferernceProvider

#argparse all the params to be determined
parser = argparse.ArgumentParser(add_help=False)

parser.add_argument('--key_channel_idx', default=0, type=int, help="where to put the key and not the message")
#no idea where to fix this. default should be fine. parser.add_argument('--fpr', default=1e-6, type=float, help="desired fpr")
parser.add_argument("--message_length",type=int,default=256,help="message length to be encoded.")


class T2SUProvider(WmProvider):

    def __init__(self,
                filepath_keys = None,
                 message_length: int = 256,
                 key_length: int = 16,
                 tau: float = 0.674,
                 offset: int = 0,
                 message = None,
                 large = False,
                 bit_accuracy_threshold = 0.68359375,
                 **kwargs):
        super().__init__(**kwargs)

        
        #.fpr = fpr

        #latent size n
        self.latent_bits = self.num_channels * self.latent_resolution**2
        self.individual_latent_shape = (self.num_channels,self.latent_resolution,self.latent_resolution)
        self.message_length = message_length
        self.key_length = key_length

        self.offset = offset      
        self.bit_accuracy_threshold = bit_accuracy_threshold
        if large:
            from .messages_short import MESSAGES as MESSAGES_SHORT
            from .messages_large import MESSAGES as MESSAGES_LONG
            from .nonces_large import NONCES
        else:
            from .messages_short import MESSAGES as MESSAGES_SHORT
            from .messages_long import MESSAGES as MESSAGES_LONG
            from .nonces_2 import NONCES

        #MESSAGES = [m[:self.message_width_in_bytes] for m in MESSAGES]  # trim to message_width_in_bytes to fit our required message length
        from .keys_2 import KEYS
        self.messages_long = MESSAGES_LONG
        self.messages_short = MESSAGES_SHORT
        self.key = KEYS[0]
        self.nonces = NONCES

                        
    def get_wm_type(self) -> str:
        return "T2SU"
    
    def _prng(self,nonce_bytes):
        #init key nonce and PRNG
        key = self.key
        cipher = ChaCha20.new(key=key, nonce=nonce_bytes)

        bunchofzeros = bytes((self.latent_bits * 2) // 8)
        randomness = cipher.encrypt(bunchofzeros)
        return self._unpack_bytes(randomness)

    def encode(self,message):
        # 0 -> -1, 1 -> 1

        #run chach20
        nonce_bytes = self.nonces[self.offset]

        randomness = self._prng(nonce_bytes)
        positions = np.bool(randomness[:self.latent_bits])


        # #equal positions for debugging
        # positions = np.concatenate(
        #         [np.zeros(self.latent_bits//2,dtype=bool),
        #          np.ones(self.latent_bits//2,dtype=bool)])
        # np.random.shuffle(positions)

        capacity = np.count_nonzero(positions)
        blocklength = capacity // self.message_length
        mesprime = self.rep_encode(message,blocklength)
        mesprime = np.concatenate([mesprime,np.zeros(capacity - len(mesprime))])
        c = (mesprime + randomness[self.latent_bits:self.latent_bits+len(mesprime)]) %2
        #padding
        ctensor = torch.from_numpy(1 - 2*c).float().to(self.device)
        #print(ctensor)
        #get the random values
        z = torch.randn(self.individual_latent_shape).to(self.device).flatten()
        tail = torch.topk(z.abs(), k=capacity, dim=0, largest=True, sorted=False)
        central = torch.topk(z.abs(), k=self.latent_bits-capacity, dim=0, largest=False, sorted=False)
        #signs for central
        centralsings = torch.from_numpy(randomness[-len(central.values):]).float().to(self.device)
        centralsings = 1 - 2*centralsings
        #print(centralsings)
        #encode stuff
        z_w = torch.zeros(self.latent_bits).to(self.device)
        #print("pos",type(positions),"z",type(z))
        z_w[positions] = tail.values * ctensor
        z_w[~positions] = central.values * centralsings

        #print(z_w[positions])
        #print(z_w[~positions])
        return z_w.reshape(self.individual_latent_shape).to(self.device)
    
    def rep_encode(self,message,blocklength):
        return np.repeat(message, blocklength)
    
    def rep_decode(self,enc,blocklength):
        enc = np.asarray(enc)
        if enc.size % int(blocklength) != 0:
            raise ValueError("encoded length must be divisible by k")
        orig_dtype = enc.dtype
        vals = enc.astype(np.uint8).reshape(-1, int(blocklength))
        sums = vals.sum(axis=1)
        decoded = (sums > (int(blocklength) // 2)).astype(np.uint8)
        return decoded.astype(orig_dtype)
        
    def get_wm_latents(self, **kwargs) -> typing.Dict[str, any]:
        latents_torch = []
        current_messages = []

        for i in range(self.offset,self.batch_size + self.offset):
             # get the message, key and nonce
            message_bytes = self.messages_long[i] 
            #ToDo unpack message bits
            message_bits = self._unpack_bytes(message_bytes)
            
            initial_latents = self.encode(message_bits)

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
    
    def decode(self,latent,nonce):
        randomness = self._prng(nonce)
        positions = np.bool(randomness[:self.latent_bits])
        capacity = np.count_nonzero(positions)
        blocklength = capacity // self.message_length
        #decrypt
        z_pos = latent.flatten().cpu().numpy()[positions]
        signs = np.array(z_pos < 0,dtype=int)
        otp = randomness[self.latent_bits:self.latent_bits+len(signs)]
        mdec = (signs + otp) % 2

        #unpad
        mdec = mdec[:blocklength * self.message_length]
        #decode
        mes = self.rep_decode(mdec,blocklength)
        
        return mes
    
    def get_accuracies(self, latents: typing.Union[torch.Tensor, np.array],**kwargs) -> typing.Dict[str, any]:
        
        accuracies = list()
        messages_recovered=list()

        for i,latent in enumerate(latents):
            perfect_match = 0
            perfect_acc = 0
            for nonce in self.nonces:#[:self.offset_debug]:

                reversed_message = self.decode(latent,nonce)

                #ori_message = self.messages_long[i+self.offset]
                #bit_acc = self.__calculate_bit_accuracy(ori_message,reversed_msg)
                best_match = 0
                best_acc = 0
                for i,mes in enumerate(self.messages_short):
                    bit_acc = self._calculate_bit_accuracy(mes,reversed_message)
                    if bit_acc > best_acc:
                        best_match = i
                        best_acc = bit_acc
                if best_acc > perfect_acc:
                    perfect_match = best_match
                    perfect_acc = best_acc
                if perfect_acc > self.bit_accuracy_threshold:
                    break

            accuracies.append(perfect_acc)
            messages_recovered.append(np.packbits(reversed_message).tobytes())


        return {
            "accuracies": accuracies,
            "bit_accuracies": accuracies,
            "message_bits_str_list": messages_recovered,
        }
    


    def _calculate_bit_accuracy(self,
                                 db_message: bytes,
                                 extracted_message: np.typing.ArrayLike) -> float:
        """
        Gett bit accuracy between extracted bits and the original message hex

        @param original_message_hex: original message in hex
        @param extracted_message_bits_str: extracted message in bits

        @return: bit accuracy
        """
        db_message = self._unpack_bytes(db_message)

        # Ensure both binary strings are of the same length, should be the case though.
        min_length = min(len(db_message), len(extracted_message))
        db_message = db_message[:min_length]
        extracted_message = extracted_message[:min_length]
        
        # Calculate bit accuracy
        matching_bits = np.count_nonzero(db_message == extracted_message)
        bit_accuracy = matching_bits / min_length
        
        return bit_accuracy  
    
    def _unpack_bytes(self,bites):
        return np.unpackbits(np.frombuffer(bites, dtype=np.uint8))
         
    
