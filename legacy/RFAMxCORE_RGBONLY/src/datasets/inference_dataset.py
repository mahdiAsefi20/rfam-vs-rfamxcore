"""
Inference Dataset for FF++ Low Quality Test Data

This dataset class is designed for inference/testing on a different directory structure
than the original FF++ dataset. It inherits from BaseDataset and works with a simplified
folder structure where:
- DF/, F2F/, FS/, NT/ contain fake/manipulated images
- original/ contains real images
- All/ contains all images with manipulation type prefix

Directory Structure:
    root/
    ├── All/           # All images with prefix (e.g., DF_004_982_000.png)
    ├── DF/            # Deepfakes
    │   └── inference/ # Or direct images
    ├── F2F/           # Face2Face
    ├── FS/            # FaceSwap
    ├── NT/            # NeuralTextures
    └── original/      # Real images
"""

import os
import glob
from PIL import Image
import torch
import numpy as np
from typing import List, Tuple, Optional, Union

# Import base dataset - adjust import path as needed
from datasets.base_dataset import BaseDataset, normalizer
from frequency_aware_cue import frequency_aware_cue


class InferenceDataset(BaseDataset):
    """
    Inference Dataset for FF++ Low Quality Test Data.
    
    A child class of BaseDataset that works with a simplified directory structure
    for inference/testing purposes.
    
    Args:
        root (str): Root directory path containing the dataset folders
        transform: Image transformations to apply
        num_classes (int): Number of classes (default: 2 for real/fake)
        alpha (float): Alpha parameter for frequency aware cue
        filter (str): Filter type for frequency aware cue ("high_pass", "low_pass", etc.)
        fake_types (list): List of manipulation types to include 
                          (default: ["DF", "F2F", "FS", "NT"])
        include_original (bool): Whether to include original/real images (default: True)
        use_all_folder (bool): Use the All/ folder instead of individual folders (default: False)
        data_subfolder (str): Subfolder name within each type folder (e.g., "inference")
                             Set to None if images are directly in the type folder
        return_path (bool): If True, also return the image path (useful for inference)
    
    Example:
        >>> from torchvision import transforms
        >>> transform = transforms.Compose([
        ...     transforms.Resize((224, 224)),
        ...     transforms.ToTensor()
        ... ])
        >>> dataset = InferenceDataset(
        ...     root="/path/to/FF++_low_quality_test_only",
        ...     transform=transform,
        ...     fake_types=["DF"],
        ...     data_subfolder="inference"
        ... )
        >>> img, freq, label = dataset[0]
    """
    
    # Mapping from folder names to manipulation types
    FOLDER_TO_TYPE = {
        "DF": "Deepfakes",
        "F2F": "Face2Face",
        "FS": "FaceSwap",
        "NT": "NeuralTextures",
        "original": "original"
    }
    
    # Label mapping: 0 = real, 1 = fake
    LABEL_REAL = 0
    LABEL_FAKE = 1
    
    def __init__(
        self,
        root: str,
        transform=None,
        num_classes: int = 2,
        alpha: float = 0.33,
        filter: str = "high_pass",
        fake_types: Optional[List[str]] = None,
        include_original: bool = True,
        use_all_folder: bool = False,
        data_subfolder: Optional[str] = None,
        return_path: bool = False
    ):
        super(InferenceDataset, self).__init__(
            root=root, 
            transform=transform, 
            num_classes=num_classes,
            alpha=alpha,
            filter=filter
        )
        
        self.fake_types = fake_types if fake_types is not None else ["DF", "F2F", "FS", "NT"]
        self.include_original = include_original
        self.use_all_folder = use_all_folder
        self.data_subfolder = data_subfolder
        self.return_path = return_path
        
        # Validate and collect image paths
        self.imgs = self._load_image_paths()
        
        print(f"[InferenceDataset] Loaded {len(self.imgs)} images")
        self._print_statistics()
    
    def _load_image_paths(self) -> List[Tuple[str, int, Optional[str]]]:
        """
        Load all image paths based on the directory structure.
        
        Returns:
            List of tuples: (image_path, label, manipulation_type)
        """
        imgs = []
        
        if self.use_all_folder:
            imgs = self._load_from_all_folder()
        else:
            imgs = self._load_from_type_folders()
        
        return imgs
    
    def _load_from_all_folder(self) -> List[Tuple[str, int, Optional[str]]]:
        """
        Load images from the All/ folder.
        Files are expected to be named like: DF_004_982_000.png
        
        Returns:
            List of tuples: (image_path, label, manipulation_type)
        """
        imgs = []
        all_folder = os.path.join(self.root, "All")
        
        if not os.path.exists(all_folder):
            raise FileNotFoundError(f"'All' folder not found at: {all_folder}")
        
        # Get all PNG files
        image_files = glob.glob(os.path.join(all_folder, "*.png"))
        image_files.extend(glob.glob(os.path.join(all_folder, "*.jpg")))
        image_files.extend(glob.glob(os.path.join(all_folder, "*.jpeg")))
        
        for img_path in image_files:
            filename = os.path.basename(img_path)
            
            # Parse the filename to determine type
            # Expected format: TYPE_XXX_YYY_ZZZ.png (e.g., DF_004_982_000.png)
            parts = filename.split('_')
            
            if len(parts) >= 2:
                type_prefix = parts[0].upper()
                
                if type_prefix == "ORIGINAL" or type_prefix == "REAL":
                    label = self.LABEL_REAL
                    manip_type = "original"
                elif type_prefix in ["DF", "F2F", "FS", "NT"]:
                    if type_prefix in [t.upper() for t in self.fake_types]:
                        label = self.LABEL_FAKE
                        manip_type = type_prefix
                    else:
                        continue  # Skip this fake type
                else:
                    # Unknown prefix, assume fake
                    label = self.LABEL_FAKE
                    manip_type = type_prefix
            else:
                # Cannot determine type from filename, skip
                continue
            
            imgs.append((img_path, label, manip_type))
        
        return imgs
    
    def _load_from_type_folders(self) -> List[Tuple[str, int, Optional[str]]]:
        """
        Load images from individual type folders (DF/, F2F/, FS/, NT/, original/).
        
        Returns:
            List of tuples: (image_path, label, manipulation_type)
        """
        imgs = []
        
        # Load fake images from each manipulation type folder
        for fake_type in self.fake_types:
            type_folder = os.path.join(self.root, fake_type)
            
            if not os.path.exists(type_folder):
                print(f"[Warning] Folder not found: {type_folder}")
                continue
            
            # Check if there's a subfolder (e.g., inference/)
            if self.data_subfolder:
                search_folder = os.path.join(type_folder, self.data_subfolder)
            else:
                search_folder = type_folder
            
            # Get all image files
            image_files = glob.glob(os.path.join(search_folder, "*.png"))
            image_files.extend(glob.glob(os.path.join(search_folder, "*.jpg")))
            image_files.extend(glob.glob(os.path.join(search_folder, "*.jpeg")))
            
            for img_path in image_files:
                imgs.append((img_path, self.LABEL_FAKE, fake_type))
        
        # Load real/original images
        if self.include_original:
            original_folder = os.path.join(self.root, "original")
            
            if os.path.exists(original_folder):
                # Check if there's a subfolder
                if self.data_subfolder:
                    search_folder = os.path.join(original_folder, self.data_subfolder)
                    if not os.path.exists(search_folder):
                        search_folder = original_folder
                else:
                    search_folder = original_folder
                
                # Get all image files
                image_files = glob.glob(os.path.join(search_folder, "*.png"))
                image_files.extend(glob.glob(os.path.join(search_folder, "*.jpg")))
                image_files.extend(glob.glob(os.path.join(search_folder, "*.jpeg")))
                
                for img_path in image_files:
                    imgs.append((img_path, self.LABEL_REAL, "original"))
            else:
                print(f"[Warning] Original folder not found: {original_folder}")
        
        return imgs
    
    def _print_statistics(self):
        """Print dataset statistics."""
        fake_count = sum(1 for img in self.imgs if img[1] == self.LABEL_FAKE)
        real_count = sum(1 for img in self.imgs if img[1] == self.LABEL_REAL)
        
        print(f"[InferenceDataset] Real images: {real_count}, Fake images: {fake_count}")
        
        # Print per-type statistics
        type_counts = {}
        for img in self.imgs:
            manip_type = img[2] if len(img) > 2 else "unknown"
            type_counts[manip_type] = type_counts.get(manip_type, 0) + 1
        
        print(f"[InferenceDataset] Per-type counts: {type_counts}")
    
    def __getitem__(self, idx: int):
        """
        Get a single sample.
        
        Args:
            idx: Index of the sample to retrieve
            
        Returns:
            If return_path is False:
                norm_image: Normalized image tensor
                norm_freq: Normalized frequency cue tensor
                label: Label (0 for real, 1 for fake)
            If return_path is True:
                norm_image, norm_freq, label, img_path
        """
        img_path = self.imgs[idx][0]
        label = self.imgs[idx][1]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transform
        image = self.transform(image)
        
        # Compute frequency aware cue
        freq = frequency_aware_cue(image, self.alpha, self.filter)
        
        # Normalize
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
        norm_image = normalizer(image, mean, std)
        norm_freq = normalizer(freq, mean, std)
        
        if self.return_path:
            return norm_image, norm_freq, label, img_path
        
        return norm_image, norm_freq, label
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.imgs)
    
    def get_label_distribution(self) -> dict:
        """Get the distribution of labels in the dataset."""
        fake_count = sum(1 for img in self.imgs if img[1] == self.LABEL_FAKE)
        real_count = sum(1 for img in self.imgs if img[1] == self.LABEL_REAL)
        return {"real": real_count, "fake": fake_count}
    
    def get_type_distribution(self) -> dict:
        """Get the distribution of manipulation types in the dataset."""
        type_counts = {}
        for img in self.imgs:
            manip_type = img[2] if len(img) > 2 else "unknown"
            type_counts[manip_type] = type_counts.get(manip_type, 0) + 1
        return type_counts
    
    def get_paths_by_type(self, manip_type: str) -> List[str]:
        """
        Get all image paths for a specific manipulation type.
        
        Args:
            manip_type: Manipulation type (e.g., "DF", "F2F", "original")
            
        Returns:
            List of image paths for the specified type
        """
        return [img[0] for img in self.imgs if (len(img) > 2 and img[2] == manip_type)]
    
    def get_paths_by_label(self, label: int) -> List[str]:
        """
        Get all image paths for a specific label.
        
        Args:
            label: Label (0 for real, 1 for fake)
            
        Returns:
            List of image paths for the specified label
        """
        return [img[0] for img in self.imgs if img[1] == label]


class InferenceDatasetSimple(InferenceDataset):
    """
    A simplified version of InferenceDataset for quick setup.
    
    This class provides sensible defaults for common use cases:
    - Uses only Deepfakes (DF) by default
    - Includes original images
    - Looks for images in 'inference' subfolder
    
    Example:
        >>> dataset = InferenceDatasetSimple(
        ...     root="/path/to/FF++_low_quality_test_only",
        ...     transform=transform
        ... )
    """
    
    def __init__(
        self,
        root: str,
        transform=None,
        **kwargs
    ):
        # Set defaults for simple usage
        defaults = {
            "fake_types": ["DF"],
            "include_original": True,
            "data_subfolder": "inference",
            "return_path": False
        }
        defaults.update(kwargs)
        
        super(InferenceDatasetSimple, self).__init__(
            root=root,
            transform=transform,
            **defaults
        )


# Convenience function for creating dataloaders
def create_inference_dataloader(
    root: str,
    transform,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 4,
    **dataset_kwargs
):
    """
    Create a DataLoader for inference.
    
    Args:
        root: Root directory of the dataset
        transform: Image transformations
        batch_size: Batch size for the dataloader
        shuffle: Whether to shuffle the data
        num_workers: Number of worker processes
        **dataset_kwargs: Additional arguments for InferenceDataset
        
    Returns:
        torch.utils.data.DataLoader
    """
    from torch.utils.data import DataLoader
    
    dataset = InferenceDataset(
        root=root,
        transform=transform,
        **dataset_kwargs
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader


if __name__ == "__main__":
    # Example usage and testing
    from torchvision import transforms
    
    # Define transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    
    # Example 1: Using the full InferenceDataset
    print("=" * 50)
    print("Example 1: Full InferenceDataset")
    print("=" * 50)
    
    # dataset = InferenceDataset(
    #     root="/path/to/FF++_low_quality_test_only",
    #     transform=transform,
    #     fake_types=["DF"],
    #     data_subfolder="inference"
    # )
    
    # Example 2: Using the simplified version
    print("\n" + "=" * 50)
    print("Example 2: Simplified InferenceDataset")
    print("=" * 50)
    
    # simple_dataset = InferenceDatasetSimple(
    #     root="/path/to/FF++_low_quality_test_only",
    #     transform=transform
    # )
    
    # Example 3: Using the All/ folder
    print("\n" + "=" * 50)
    print("Example 3: Using All/ folder")
    print("=" * 50)
    
    # all_dataset = InferenceDataset(
    #     root="/path/to/FF++_low_quality_test_only",
    #     transform=transform,
    #     use_all_folder=True
    # )
    
    print("\nDataset classes created successfully!")
    print("Uncomment the code blocks above with your actual data path to test.")
