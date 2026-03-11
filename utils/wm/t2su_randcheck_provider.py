from .t2su_provider import T2SUProvider
import argparse
import typing
import torch
import numpy as np
from scipy.stats import binom

#parser = argparse.ArgumentParser(add_help=False)


class T2SURandCheckProvider(T2SUProvider):
    def __init__(self,
                 **kwargs):
        super().__init__(**kwargs)

    def get_wm_type(self):
        return "T2SURandCheck"
    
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
        random, mes = self.rep_decode(mdec,blocklength)
        
        return random, mes
    
    def rep_decode(self,enc,blocklength,beta_error=0.2,total_fpr = 0.1):
        enc = np.asarray(enc)
        if enc.size % int(blocklength) != 0:
            raise ValueError("encoded length must be divisible by k")

        #thresholds
        beta_error = 0.2
        lower = binom.ppf(beta_error / 2, blocklength, 0.5, loc=0)
        upper = binom.ppf(1-(beta_error / 2), blocklength, 0.5, loc=0)
        threshold_total = binom.ppf(1-total_fpr,self.message_length,beta_error,loc=0)

        orig_dtype = enc.dtype
        vals = enc.astype(np.uint8).reshape(-1, int(blocklength))
        
        sums = vals.sum(axis=1)

        outside_mask = (sums < lower) | (sums > upper) #check if count is in center region
        nonrandom_bins = np.sum(outside_mask) #count how many blocks are actually good

      
        if nonrandom_bins < threshold_total:
            return False,None

        decoded = (sums > (int(blocklength) // 2)).astype(np.uint8)
        return True, decoded.astype(orig_dtype)


    def get_accuracies(self, latents: typing.Union[torch.Tensor, np.array],**kwargs) -> typing.Dict[str, any]:
        accuracies = list()
        messages_recovered=list()

        for i,latent in enumerate(latents):
            perfect_match = 0
            perfect_acc = 0
            for nonce in self.nonces:#[:self.offset_debug]:

                nonrandom, reversed_message = self.decode(latent,nonce)
                if not nonrandom:
                    continue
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
            #report default message 0 because there is no none?
            messages_recovered.append(self.messages_short[perfect_match])


        return {
            "accuracies": accuracies,
            "bit_accuracies": accuracies,
            "message_bits_str_list": messages_recovered,
        }
    
