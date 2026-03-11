import torch
import tqdm
import sys

from torchvision.transforms import functional as TF

from PIL import Image
#import json
from utils.utils import log_to_file
import numpy as np

from glob import glob
import os
import cleanfid
from cleanfid.features import build_feature_extractor
#from cleanfid.fid import get_folder_features
from cleanfid.fid import *
from torchvision.transforms import InterpolationMode
import argparse


class Args:
    pass


def collate_fn(batch):
    """
    Custom collate function to handle batches of images, original token sequences, and metadata.
    """
    images, tokenseq_originals, datas = zip(*batch)

    # Convert list of original token sequences to a tensor
    tokenseq_originals = [tokenseq_original if tokenseq_original is not None else torch.tensor([]) for tokenseq_original in tokenseq_originals]
    tokenseq_originals = torch.stack(tokenseq_originals)

    return images, tokenseq_originals, datas


class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, image_files, _perturbspecs, transform=None, device=torch.device("cuda")):
        self.image_files = image_files
        self.num_perturbs = len(_perturbspecs)
        self.perturbspecs = _perturbspecs
        self.transform = transform
        self.device = device

    def __len__(self):
        return len(self.image_files) * self.num_perturbs

    def __getitem__(self, idx):
        imagenr = idx // self.num_perturbs
        perturbnr = idx % self.num_perturbs
        pertrubk, perturbspec = self.perturbspecs[perturbnr]
        image_pil = Image.open(self.image_files[imagenr])
        image = TF.to_tensor(image_pil)    #.to(self.device)

        tokenseq_original = image_pil.info.get("tokens", None)
        tokenseq_original = torch.tensor(json.loads(tokenseq_original)) if tokenseq_original is not None else None

        _image = image
            
        return _image, tokenseq_original, (self.image_files[imagenr].name, pertrubk)


DEBUG = True
DEBUG = False

POST_COLLATE_PERTURBS = {"ae_sd15", "ae_flux1", "ctrl_sd21.60", "ctrl_sd14.50"}




resizer_collection = {"nearest": InterpolationMode.NEAREST,
                      "box": InterpolationMode.BOX,
                      "bilinear": InterpolationMode.BILINEAR,
                      "hamming": InterpolationMode.HAMMING,
                      "bicubic": InterpolationMode.BICUBIC,
                      "lanczos": InterpolationMode.LANCZOS}

class CenterCropLongEdge(object):
    """
    this code is borrowed from https://github.com/ajbrock/BigGAN-PyTorch
    MIT License
    Copyright (c) 2019 Andy Brock
    """ 
    def __call__(self, img):
        return TF.center_crop(img, min(img.size))

    def __repr__(self):
        return self.__class__.__name__


def my_get_folder_features(
    fdir: str,
    model: None,
    num_workers: int = 12,
    start = 0,
    end = 2000,
    shuffle: bool = False,
    seed: int = 0,
    batch_size: int = 128,
    device: torch.device = torch.device("cuda"),
    mode: str = "clean",
    custom_fn_resize = None,
    description: str = "",
    verbose: bool = True,
    custom_image_tranform = None,
) -> np.ndarray:
    """
    Extracts features from images in a specified folder or zip file using a given model.

    Args:
        fdir: Directory or zip file containing images.
        model: Model to use for feature extraction.
        num_workers: Number of worker threads to use.
        num: Number of images to process. If None, processes all images.
        shuffle: Whether to shuffle the files before processing.
        seed: Seed for random number generator, used when shuffle is True.
        batch_size: Batch size for processing.
        device: Device to use for computation (e.g., "cuda" or "cpu").
        mode: Mode of operation, affects preprocessing.
        custom_fn_resize: Custom function for resizing images.
        description: Description of the operation for logging purposes.
        verbose: Whether to print verbose messages.
        custom_image_tranform: Custom function for additional image transformations.

    Returns:
        np.ndarray: Numpy array of extracted features.
    """
    # get all relevant files in the dataset
   
    files = sorted(
            [
                file
                for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
                for file in glob(os.path.join(fdir, f"**/*.png"), recursive=True)
            ]
        )

    files = files[start:end]
    if verbose:
        print(f"Found {len(files)} images in the folder {fdir}")
        print(f"start {start} end {end}")
    # use a subset number of files if needed
    np_feats = get_files_features(
        files,
        model,
        num_workers=num_workers,
        batch_size=batch_size,
        device=device,
        mode=mode,
        custom_fn_resize=custom_fn_resize,
        custom_image_tranform=custom_image_tranform,
        description=description,
        fdir=fdir,
        verbose=verbose,
    )
    return np_feats

def truncated_fid(   
         fdir1: str,
        fdir2: str,
        start=0,
        end=2000,
        mode: str = "clean",
        num_workers: int = 0,
        batch_size: int = 8,
        device: torch.device = torch.device("cuda"),
        verbose: bool = True,
        custom_image_tranform=None,
        custom_fn_resize=None,
        max_number=2000,
        model_name: str = "inception_v3",
        custom_feat_extractor = None,
        use_dataparallel: bool = True,
    ) -> float:
    """
    Computes the Frechet Inception Distance (FID) score between two folders of images.

    Args:
        fdir1 (str): The path to the first folder of images.
        fdir2 (str): The path to the second folder of images.
        feat_model: The model used to extract features from images.
        mode (str): The mode of operation, affects preprocessing.
        num_workers (int): The number of worker threads for loading data. Defaults to 0.
        batch_size (int): The batch size for processing images. Defaults to 8.
        device (torch.device): The device to run the calculations on. Defaults to CUDA.
        verbose (bool): If True, print progress messages. Defaults to True.
        custom_image_tranform: Custom transformations to apply to images. Defaults to None.
        custom_fn_resize: Custom function for resizing images. Defaults to None.

    Returns:
        float: The calculated FID score between the two folders.
    """
    if custom_feat_extractor is None and model_name == "inception_v3":
        feat_model = build_feature_extractor(
            mode, device, use_dataparallel=use_dataparallel
        )
    elif custom_feat_extractor is None and model_name == "clip_vit_b_32":
        from cleanfid.clip_features import CLIP_fx, img_preprocess_clip

        clip_fx = CLIP_fx("ViT-B/32", device=device)
        feat_model = clip_fx
        custom_fn_resize = img_preprocess_clip
    else:
        feat_model = custom_feat_extractor

    fbname1 = os.path.basename(fdir1)

    
    np_feats1 = my_get_folder_features(
        fdir1,
        feat_model,
        num_workers=num_workers,
        batch_size=batch_size,
        device=device,
        mode=mode,
        description=f"FID {fbname1} : ",
        verbose=True,
        custom_image_tranform=custom_image_tranform,
        custom_fn_resize=custom_fn_resize,
        start=start,
        end=end
    )
    mu1 = np.mean(np_feats1, axis=0)
    sigma1 = np.cov(np_feats1, rowvar=False)
    # get all inception features for the second folder
    fbname2 = os.path.basename(fdir2)
    np_feats2 = my_get_folder_features(
        fdir2,
        feat_model,
        num_workers=num_workers,
        batch_size=batch_size,
        device=device,
        mode=mode,
        description=f"FID {fbname2} : ",
        verbose=True,
        custom_image_tranform=custom_image_tranform,
        custom_fn_resize=custom_fn_resize,
        start=start,
        end=end    )
    mu2 = np.mean(np_feats2, axis=0)
    sigma2 = np.cov(np_feats2, rowvar=False)
    fid = frechet_distance(mu1, sigma1, mu2, sigma2)
    return fid


def eval_cleanfid_one(generated_path,
                real_path='/home/thietj22/imagenet/val',
                save_path  ="./data/quality/",
                batch_size=512,
                num_workers=16,
                device=0,
                mode='clean',
                model_name='inception_v3',
                verbose=False,
                resize_size=256,
                nosave=False,
                ):
    """
    Compute FID between generated images and ImageNet using clean-FID
    
    Args:
        generated_path (str): Path to folder containing generated images
        dataset (str): Dataset to use for FID computation ('imagenet' or 'custom')
        real_path (str): Path to custom reference dataset (if dataset=custom)
        batch_size (int): Batch size for processing
        num_workers (int): Number of workers for data loading
        device (str): Device to use (cuda/cpu)
        mode (str): FID computation mode ('clean', 'legacy_pytorch', 'legacy_tensorflow')
        model_name (str): Model to use for feature extraction ('inception_v3', 'clip_vit_b_32')
        verbose (bool): Enable verbose output
        resize_size (int): Resize size for pre-processing
    """
    
    print("=== clean-FID Configuration ===")
    print(f"Generated images path: {generated_path}")
    print(f"Real reference path: {real_path}")
    print(f"Mode: {mode}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print("=" * 40)

    device = torch.device("cuda", device)
    
    # Verify paths exist
    if not os.path.exists(generated_path):
        # try 2000 as a fallback
        #generated_path = generated_path.replace("50000samples", "2000samples")
        #if not os.path.exists(generated_path):
        raise FileNotFoundError(f"Generated images path does not exist: {generated_path}")
    
    if not os.path.exists(real_path):
        raise FileNotFoundError(f"Custom reference path does not exist: {real_path}")
    
    # Count generated images
    generated_count = 0
    for root, dirs, files in os.walk(generated_path):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                generated_count += 1
    print(f"Found {generated_count} generated images")

    # retrieve on of the generated images and get the image size
    sample_image_path = os.path.join(generated_path, os.listdir(generated_path)[0])
    sample_image = Image.open(sample_image_path)
    image_size = sample_image.size
    print(f"Sample image size: {image_size[0]}x{image_size[1]} pixels")

    # set size for reference images
    if resize_size is None:
        # Use the size of the sample image if resize_size is not provided
        resize_size = min(image_size)
        print(f"Using sample image size for resizing: {resize_size}")
    
    # passed to compute fid later
    center_crop_trsf = CenterCropLongEdge()
    def resize_and_center_crop(image_np):
        image_pil = Image.fromarray(image_np) 
        image_pil = center_crop_trsf(image_pil)
        image_pil = image_pil.resize((resize_size, resize_size), Image.LANCZOS)
        return np.array(image_pil)

    # Built-in dataset comparison (ImageNet)
    print(f"Computing FID with {real_path}...")
    fid_scores = list()
    for start in range(0,10000,2000):
        fid_score = truncated_fid(
        generated_path,  # generated
        real_path,  # real
        mode=mode,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
        num_workers=num_workers,
        verbose=verbose,
        custom_image_tranform=resize_and_center_crop,
        start = start,
        end = start+2000
        )
        fid_scores.append(fid_score)
        reference_info = f"Custom dataset: {real_path}"
            
        print(f"\n=== Results ===")
        print(f"FID Score: {fid_score:.4f}")
        print(f"Reference: {reference_info}")
        print(f"Generated images: {generated_count}")
            
    # Save results
    results = {
        'fid_score': fid_scores,
        'real_path': real_path,
        'generated_path': generated_path,
        'num_generated_images': generated_count,
        'mode': mode,
        'model_name': model_name,
        'batch_size': batch_size,
        'refsize': resize_size,
    }
        
    if nosave:
        return results
    else:
        #output_file = os.path.join(save_path, f'cleanfid-{resize_size}.json')
        #with open(output_file, 'w') as f:
        #    json.dump(results, f, indent=2)
        #print(f"Results saved to {output_file}")
        output_file = os.path.join(save_path, f'cleanfid-{resize_size}')
        log_to_file(filepath=output_file,
                    log_list=results.values())

    return results


parser = argparse.ArgumentParser()
parser.add_argument("--filepath_result",type=str,default="./data/quality/",help="where to store the results")
parser.add_argument("--generated_imgs",type=str,default="./images/GSreference/")
parser.add_argument("--default_imgs",type=str,default="./images/sd21vanilla/")


if __name__ == "__main__":
    args, unknown_args = parser.parse_known_args()
    print(args)
    eval_cleanfid_one(generated_path=args.generated_imgs,real_path=args.default_imgs)
  