#create as db with one table of (nonce,users) with index on nonces
from utils.wm.messages_long import MESSAGES as MESSAGES_LONG
from utils.wm.nonces_2 import NONCES
import tqdm

from utils.wm.nonce_sql_db import NonceMessageDB as Noncedb
from Crypto.Random import get_random_bytes

import argparse
parser = argparse.ArgumentParser(description="populate sqlite db")
parser.add_argument("--database_path",type=str,default="./nonceANDmessage.db")
parser.add_argument("--large",action=argparse.BooleanOptionalAction,default=False)
parser.add_argument("--max_amount",type=int,default=0, help="if to simulate larger dataset, how long shall it be?")
args, unknown_args = parser.parse_known_args()

#create table nonce,uid


print(args)

db = Noncedb(db_path=args.database_path)
db.open_connection()
if args.large:
    valid_nonce_len = len(NONCES)
    random_insert_len = args.max_amount // valid_nonce_len
    nonce_len = len(NONCES[0])
    mes_len = len(MESSAGES_LONG[0])
for nonce, message in tqdm.tqdm(zip(NONCES,MESSAGES_LONG)):
    db.insert(nonce,message)
    if args.large:
        for _ in range(random_insert_len):
            db.insert(get_random_bytes(nonce_len),get_random_bytes(mes_len))


