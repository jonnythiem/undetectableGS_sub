from Crypto.Random import get_random_bytes
import numpy as np
#import nonces
# import users long
#  

def nonces(filename,length = 100000):
    from nonces_2 import NONCES

    existing_len = len(NONCES)
    if length % existing_len != 0:
        raise ValueError(f"new length {length} is not a multiple of {existing_len}")
    every = length // existing_len
    with open(filename, 'w') as file:
        file.write(f"NONCES = [\n")
        for nonce in NONCES:
            file.write(f'    {nonce},\n')
            for _ in range(every):
                random_bytes = get_random_bytes(len(nonce))
                # Get the repr of bytes, which Python can later evaluate to bytes
                byte_string = repr(random_bytes)
                file.write(f'    {byte_string},\n')
        file.write("]\n")

# keep user constant. just way easier to implement
def user(filename,length=100000):
    from messages_long import MESSAGES
    from messages_short import MESSAGES as mes_short

    existing_len = len(MESSAGES)
    if length % existing_len != 0:
        raise ValueError(f"new length {length} is not a multiple of {existing_len}")
    every = length // existing_len
    with open(filename, 'w') as file:
        file.write(f"MESSAGES = [\n")
        for uid in MESSAGES:
            file.write(f'    {uid},\n')
            subset = np.random.choice(mes_short,size = every)
            for fill_id in subset:
                file.write(f'    {fill_id},\n')
        file.write("]\n")


nonces("nonces_large.py",length = 100000)
user("messages_large.py",length = 100000)

