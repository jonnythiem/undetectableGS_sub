from PIL import Image
import torch
import pickle
import os
import argparse

from utils.wm.wm_utils import WmProviders
from utils.wm.gs_official_provider import parser as gs_ref_parser
from utils.wm.gs_optimised_provider import parser as gs_opt_parser
from utils.wm.prc_provider import parser as prc_parser
from utils.wm.gs_chroma_provider import parser as gs_chroma_parser


from utils.prompt_utils import PROMPTS_SD_LIST, get_huggingface_list

from utils.pipe import pipe_utils
from datetime import datetime
from utils.utils import set_random_seed


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from utils.wm.keys import KEYS
from utils.wm.messages_2 import MESSAGES
from utils.wm.nonces_2 import NONCES
from Crypto.Random import get_random_bytes

# set seeds




# args
parser = argparse.ArgumentParser(description="removal_mass_experiment", parents=[gs_ref_parser, gs_opt_parser,gs_chroma_parser,prc_parser])  # add your parser here  <---------------------------------------------------------------------------------------------- HERE
# wm_type
parser.add_argument("--wm_type", type=str, default="GSreference", choices=[
    "GSreference","PRC","GSppReference","vanilla","T2S","T2SU"])  # add your new wm_type here 

parser.add_argument("--prompt_dataset_split", type=str, default="train")

# model
parser.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-2-1-base")
parser.add_argument("--scheduler", type=str, default="DDIM")

# experiments settings
parser.add_argument("--batch_size", type=int, default=5, help="should devide amount, otherwise untested")
parser.add_argument("--resolution", type=int, default=512)
parser.add_argument("--num_inference_steps", type=int, default=50)
parser.add_argument("--num_inversion_steps", type=int, default=50)
parser.add_argument("--guidance_scale", type=float, default=7.5)
parser.add_argument("--experiment",type=str,default="lpips_create",choices=["normal_img","special_GS_config","lpips_create","special_GS_config_batch"])
parser.add_argument("--filepath",type=str,default="./data/noisy/")
parser.add_argument("--filepath_imgs",type=str,default="./lpips/")
parser.add_argument("--exact_inversion",action=argparse.BooleanOptionalAction,default=False)

parser.add_argument("--distortion",nargs="*",type=str,default=None)
parser.add_argument("--distortion_value",nargs="*",type=float,default=None)

parser.add_argument("--amount",type=int,default=10)
parser.add_argument("--seed",type=int,default=1337)
parser.add_argument("--repeats",type=int,default=1)

args, unknown_args = parser.parse_known_args()


print(args)
FILEPATH = args.filepath
set_random_seed(args.seed)
BATCH_SIZE = args.batch_size

# ------------------->>>> get prompts <<<<-----------------------
all_prompts = get_huggingface_list(amount=args.amount,split=args.prompt_dataset_split) #PROMPTS_SD_LIST
# while len(all_prompts) < args.amount:
#     all_prompts = [*all_prompts,*all_prompts]
#     all_prompts=all_prompts[:args.amount]

#all_prompts = PROMPTS_SD_LIST
prompts = all_prompts[:int(args.amount)]  # <---------------------------------------------------------------------------------------------- HERE

pipe_provider = pipe_utils.get_pipe_provider(pretrained_model_name_or_path=args.model_id,
                                             schedulers_name=args.scheduler,
                                             resolution=args.resolution,
                                             device=DEVICE,
                                             eager_loading=True,
                                             disable_tqdm=True)
if args.experiment == "normal_img":
    folder_path = args.filepath_imgs+"sd21vanilla"+"/"
    os.makedirs(folder_path, exist_ok=True)
    repeats = args.amount // BATCH_SIZE
    for rep in range(repeats):
            offset =int(rep*BATCH_SIZE) #for prompts
            print(rep,offset,len(prompts))
            latent = torch.randn((BATCH_SIZE, 4, 64, 64)).to(DEVICE)
            results_generation = pipe_provider.generate(prompts=prompts[offset:offset+BATCH_SIZE],
                                            num_inference_steps=args.num_inference_steps,
                                            guidance_scale=args.guidance_scale,
                                            latents=latent,)
            generated_images_PIL = results_generation["images_PIL"]  # list of PIL images
            #save
            for i,img in enumerate(generated_images_PIL):
                index = rep*BATCH_SIZE+i
                img.save(folder_path+str(index)+".png")


if args.experiment == "special_GS_config":
    method = "GSreference"

    for mode in ["samekey_samenonce","newkey_newnonce"]:
        #create img folder
        folder_path = args.filepath_imgs+method+"/"+mode
        os.makedirs(folder_path, exist_ok=True)
        folder_path = folder_path+"/"
        repeats = args.amount // BATCH_SIZE
        if mode == "samekey_samenonce":
            k = get_random_bytes(32)
            eta = get_random_bytes(12)  
        for rep in range(repeats):
            print(method,rep,mode)
            offset =int(rep*BATCH_SIZE) #for prompts
            print(rep,offset,len(prompts))
            
            if mode == "samekey_samenonce":
                key = k
                nonce = [eta for _ in range(BATCH_SIZE)]  
                message = MESSAGES[offset:offset+BATCH_SIZE]
            elif mode == "newkey_newnonce":
                key = KEYS[offset:offset+BATCH_SIZE]
                nonce = NONCES[offset:offset+BATCH_SIZE]
                message = MESSAGES[offset:offset+BATCH_SIZE]
            else:
                raise NotImplementedError
            
            wm_provider = WmProviders[method].value(latent_shape=(BATCH_SIZE, 4, 64, 64),
                                                    **vars(args),
                                                    offset=0,
                                                    nonce= nonce,
                                                    message= message,
                                                    key=key,
                                                    )
            wm_initial_results = wm_provider.get_wm_latents()
            wm_zT = wm_initial_results["zT_torch"]  # shape: (<batch_size>, 4, 64, 64)
            results_generation = pipe_provider.generate(prompts=prompts[offset:offset+BATCH_SIZE],
                                            num_inference_steps=args.num_inference_steps,
                                            guidance_scale=args.guidance_scale,
                                            latents=wm_zT,)
            generated_images_PIL = results_generation["images_PIL"]  # list of PIL images
            #save
            for i,img in enumerate(generated_images_PIL):
                index = rep*BATCH_SIZE+i
                img.save(folder_path+str(index)+".png")

if args.experiment == "lpips_create":
    folder_path = args.filepath_imgs+"/"+args.wm_type+"/"
    os.makedirs(folder_path, exist_ok=True)

    for i in range(args.amount):
        prompts_rep = [prompts[i] for _ in range(BATCH_SIZE)]
        message = [MESSAGES[i] for _ in range(BATCH_SIZE)]
        for j in range(0,args.repeats,BATCH_SIZE):
            print(args.wm_type,i,j)
            offset = i*args.repeats + j
            #wm provider
            if args.wm_type == "PRC":
                wm_provider = WmProviders[args.wm_type].value(latent_shape=(BATCH_SIZE, 4, 64, 64),
                                                    **vars(args),
                                                    offset=0,
                                                    filepath_keys=folder_path+"keys.pkl",
                                                    message=message
                                                    )   
                wm_initial_results = wm_provider.get_wm_latents()
         
            elif args.wm_type == "vanilla":
                wm_initial_results = {}
                wm_initial_results["zT_torch"] = torch.randn((BATCH_SIZE, 4, 64, 64),device=DEVICE)
            else: #gspp
                wm_provider = WmProviders[args.wm_type].value(latent_shape=(BATCH_SIZE, 4, 64, 64),
                                                    **vars(args),
                                                    offset=offset,
                                                    filepath_keys=folder_path+"keys.pkl",
                                                    )    
                wm_initial_results = wm_provider.get_wm_latents(custom_message_offset=i)
            
            wm_zT = wm_initial_results["zT_torch"]  # shape: (<batch_size>, 4, 64, 64)
       
            #generate images
            results_generation = pipe_provider.generate(prompts=prompts_rep,
                                            num_inference_steps=args.num_inference_steps,
                                            guidance_scale=args.guidance_scale,
                                            latents=wm_zT,)
            for idx,img in enumerate(results_generation["images_PIL"]):
                index = offset+idx
                img.save(folder_path+str(index)+".png")

if args.experiment == "special_GS_config_batch":
    method = "GSreference"

    for mode in ["samekey_samenonce","newkey_newnonce","samekey_newnonce"]:
        #create img folder
        folder_path = args.filepath_imgs+method+"/"+mode
        os.makedirs(folder_path, exist_ok=True)
        folder_path = folder_path+"/"
        repeats = args.amount // BATCH_SIZE
        if mode == "samekey_samenonce":
            k = get_random_bytes(32)
            eta = get_random_bytes(12)  

        for i in range(args.amount):
            prompts_rep = [prompts[i] for _ in range(BATCH_SIZE)]

            for j in range(0,args.repeats,BATCH_SIZE):
            #print(method,rep,mode)
                offset = i*args.repeats + j
                #print(rep,offset,len(prompts))
                message = [MESSAGES[i] for _ in range(BATCH_SIZE)]
                if mode == "samekey_samenonce":
                    key = k
                    nonce = [eta for _ in range(BATCH_SIZE)]  
                    
                elif mode == "newkey_newnonce":
                    key = KEYS[offset:offset+BATCH_SIZE]
                    nonce = NONCES[offset:offset+BATCH_SIZE]
                    
                elif mode == "samekey_newnonce":
                    key = k
                    nonce = NONCES[offset:offset+BATCH_SIZE]
                else:
                    raise NotImplementedError
                
                wm_provider = WmProviders[method].value(latent_shape=(BATCH_SIZE, 4, 64, 64),
                                                        **vars(args),
                                                        offset=0,
                                                        nonce= nonce,
                                                        message= message,
                                                        key=key,
                                                        )
                wm_initial_results = wm_provider.get_wm_latents()
                wm_zT = wm_initial_results["zT_torch"]  # shape: (<batch_size>, 4, 64, 64)
                results_generation = pipe_provider.generate(prompts=prompts_rep,
                                                num_inference_steps=args.num_inference_steps,
                                                guidance_scale=args.guidance_scale,
                                                latents=wm_zT,)
                for idx,img in enumerate(results_generation["images_PIL"]):
                    index = offset+idx
                    img.save(folder_path+str(index)+".png")

            

