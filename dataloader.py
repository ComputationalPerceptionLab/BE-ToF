import os

from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

loader = transforms.ToTensor()
MODALITIES = ("depth", "albedo", "ambient", "scene")


def _sort_key(filename):
    """Preserve the release ordering while resolving numeric-key ties."""
    stem = os.path.splitext(filename)[0]
    return int(stem), stem


def _list_files(directory):
    files = [
        name
        for name in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, name))
    ]
    return sorted(files, key=_sort_key)


class MyDataset(Dataset):
    """Load aligned depth, albedo, ambient, and scene images."""

    def __init__(self, dirc1, dirc2, dirc3, dirc4):
        self.dirc1 = dirc1
        self.dirc2 = dirc2
        self.dirc3 = dirc3
        self.dirc4 = dirc4

        self.list1 = _list_files(dirc1)
        self.list2 = _list_files(dirc2)
        self.list3 = _list_files(dirc3)
        self.list4 = _list_files(dirc4)

        stem_lists = [
            [os.path.splitext(name)[0] for name in names]
            for names in (self.list1, self.list2, self.list3, self.list4)
        ]
        if not all(stems == stem_lists[0] for stems in stem_lists[1:]):
            raise ValueError(
                "Depth, albedo, ambient, and scene directories must contain "
                "the same sample identifiers."
            )

    def __len__(self):
        return len(self.list1)

    def __getitem__(self, index):
        with Image.open(os.path.join(self.dirc1, self.list1[index])) as image:
            depth = loader(image)
        with Image.open(os.path.join(self.dirc2, self.list2[index])) as image:
            source = loader(image)
        with Image.open(os.path.join(self.dirc3, self.list3[index])) as image:
            ambient = loader(image)
        with Image.open(os.path.join(self.dirc4, self.list4[index])) as image:
            scene = loader(image)

        return depth, source, ambient, scene


def create_dataset(dataset_root, split):
    """Create an aligned four-modality dataset for a named split."""
    directories = [
        os.path.join(dataset_root, f"{split}_{modality}") for modality in MODALITIES
    ]
    return MyDataset(*directories)
 
