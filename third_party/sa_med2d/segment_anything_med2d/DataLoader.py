import os
import pickle
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import torch
import numpy as np
from glob import glob
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from .data_utils import (
    train_transforms,
    get_boxes_from_mask,
    init_point_sampling,
    get_text_label_from_mask_path,
    transform_raw_class_label,
)
import json
import random


class TestingDataset(Dataset):

    def __init__(
        self,
        data_path,
        image_size=256,
        mode="test",
        requires_name=True,
        point_num=1,
        return_ori_mask=True,
        prompt_path=None,
    ):
        """
        Initializes a TestingDataset object.
        Args:
            data_path (str): The path to the data.
            image_size (int, optional): The size of the image. Defaults to 256.
            mode (str, optional): The mode of the dataset. Defaults to 'test'.
            requires_name (bool, optional): Indicates whether the dataset requires image names. Defaults to True.
            point_num (int, optional): The number of points to retrieve. Defaults to 1.
            return_ori_mask (bool, optional): Indicates whether to return the original mask. Defaults to True.
            prompt_path (str, optional): The path to the prompt file. Defaults to None.
        """
        self.image_size = image_size
        self.return_ori_mask = return_ori_mask
        self.prompt_path = prompt_path
        self.prompt_list = (
            {} if prompt_path is None else json.load(open(prompt_path, "r"))
        )
        self.requires_name = requires_name
        self.point_num = point_num

        json_file = open(os.path.join(data_path, f"label2image_{mode}.json"), "r")
        dataset = json.load(json_file)

        self.image_paths = list(dataset.values())
        self.label_paths = list(dataset.keys())

        self.pixel_mean = [123.675, 116.28, 103.53]
        self.pixel_std = [58.395, 57.12, 57.375]

    def __getitem__(self, index):
        """
        Retrieves and preprocesses an item from the dataset.
        Args:
            index (int): The index of the item to retrieve.
        Returns:
            dict: A dictionary containing the preprocessed image and associated information.
        """
        image_input = {}
        try:
            image = cv2.imread(self.image_paths[index])
            image = (image - self.pixel_mean) / self.pixel_std
        except:
            print(self.image_paths[index])

        mask_path = self.label_paths[index]
        ori_np_mask = cv2.imread(mask_path, 0)

        if ori_np_mask.max() == 255:
            ori_np_mask = ori_np_mask / 255

        assert np.array_equal(
            ori_np_mask, ori_np_mask.astype(bool)
        ), f"Mask should only contain binary values 0 and 1. {self.label_paths[index]}"

        h, w = ori_np_mask.shape
        ori_mask = torch.tensor(ori_np_mask).unsqueeze(0)

        transforms = train_transforms(self.image_size, h, w)
        augments = transforms(image=image, mask=ori_np_mask)
        image, mask = augments["image"], augments["mask"].to(torch.int64)

        if self.prompt_path is None:
            boxes = get_boxes_from_mask(mask, max_pixel=0)
            point_coords, point_labels = init_point_sampling(mask, self.point_num)
        else:
            prompt_key = mask_path.split("/")[-1]
            boxes = torch.as_tensor(
                self.prompt_list[prompt_key]["boxes"], dtype=torch.float
            )
            point_coords = torch.as_tensor(
                self.prompt_list[prompt_key]["point_coords"], dtype=torch.float
            )
            point_labels = torch.as_tensor(
                self.prompt_list[prompt_key]["point_labels"], dtype=torch.int
            )

        image_input["image"] = image
        image_input["label"] = mask.unsqueeze(0)
        image_input["point_coords"] = point_coords
        image_input["point_labels"] = point_labels
        image_input["boxes"] = boxes
        image_input["original_size"] = (h, w)
        image_input["label_path"] = "/".join(mask_path.split("/")[:-1])

        if self.return_ori_mask:
            image_input["ori_label"] = ori_mask
        image_name = self.label_paths[index].split("/")[-1]
        if self.requires_name:
            image_input["name"] = image_name
            return image_input
        else:
            return image_input

    def __len__(self):
        return len(self.label_paths)


class TrainingDataset(Dataset):
    def __init__(
        self,
        data_dir,
        image_size=256,
        mode="train",
        requires_name=True,
        point_num=1,
        mask_num=5,
        use_large=False,
        detailed_text_prompt=False,
        per_mask=False,
        modality=None,
        single_entity=False,
        info_prob=1.0,
        use_old_size_pos=False,
        merge_masks=False,
        pathology_data_dir=None,
    ):
        """
        Initializes a training dataset.
        Args:
            data_dir (str): Directory containing the dataset.
            image_size (int, optional): Desired size for the input images. Defaults to 256.
            mode (str, optional): Mode of the dataset. Defaults to 'train'.
            requires_name (bool, optional): Indicates whether to include image names in the output. 
                Defaults to True.
            num_points (int, optional): Number of points to sample. Defaults to 1.
            num_masks (int, optional): Number of masks to sample. Defaults to 5.
            use_large (bool, optional): If True, uses a larger dataset version. Defaults to False.
            detailed_text_prompt (bool, optional): If True, uses detailed text prompts. 
                Defaults to False.
            per_mask (bool, optional): If True, returns a separate sample for each mask.
                Defaults to False.
        """
        self.image_size = image_size
        self.requires_name = requires_name
        self.point_num = point_num
        self.mask_num = mask_num
        self.detailed_text_prompt = detailed_text_prompt
        self.use_old_size_pos = use_old_size_pos
        self.info_prob = info_prob
        self.pixel_mean = [123.675, 116.28, 103.53]
        self.pixel_std = [58.395, 57.12, 57.375]

        dataset_json = os.path.join(data_dir, f"image2label_{mode}.json")
        if use_large:
            dataset_json = dataset_json.replace(".json", "_170k.json")
        dataset = json.load(open(dataset_json, "r"))

        if merge_masks:
            dataset = self._use_merged_masks_(dataset, data_dir)
        # get merged masks
        
        self.image_paths = list(dataset.keys())
        self.label_paths = list(dataset.values())
        if self.image_paths[0].startswith("images/"):
            self.image_paths = [
                os.path.join(data_dir, path) for path in self.image_paths
            ]
        if self.label_paths[0][0].startswith("masks/"):
            fixed_label_paths = []
            for paths in self.label_paths:
                fixed_paths = [os.path.join(data_dir, path) for path in paths]
                fixed_label_paths.append(fixed_paths)
            self.label_paths = fixed_label_paths
        
        # load text labels to clip embedding pickle
        # self.text2label_embedding = pickle.load(
        #     open(os.path.join(data_dir, "clip_label_embeddings.pkl"), "rb")
        # )
        self.dataset2name2idx = json.load(
            open(os.path.join(data_dir, "SAMed2D_v1_class_mapping_id.json"), "r")
        )
        
        # ensure 1 image corresponds to only 1 mask
        if per_mask:
            repeated_image_paths = []
            repeated_label_paths = []
            for i in range(len(self.image_paths)):
                for j in range(len(self.label_paths[i])):
                    repeated_image_paths.append(self.image_paths[i])
                    repeated_label_paths.append([self.label_paths[i][j]])
            self.image_paths = repeated_image_paths
            self.label_paths = repeated_label_paths

        if modality is not None:
            # filter the dataset by modality
            print(f"Filtering dataset by modality: {modality}")
            if isinstance(modality, str):
                modality = [modality]
            modality = set([m.lower() for m in modality])
            filtered_image_paths = []
            filtered_label_paths = []
            for i in range(len(self.image_paths)):
                image_modality = self._get_image_modality_(i)
                if image_modality in modality:
                    filtered_image_paths.append(self.image_paths[i])
                    filtered_label_paths.append(self.label_paths[i])
            self.image_paths = filtered_image_paths
            self.label_paths = filtered_label_paths
            
        if single_entity:
            # filter the dataset to only include single entity masks
            print("Filtering dataset to only include single entity masks")
            filtered_image_paths = []
            filtered_label_paths = []
            for i in tqdm(range(len(self.image_paths))):
                cur_label_list = []
                for mask_path in self.label_paths[i]:
                    text_label, _ = get_text_label_from_mask_path(
                        mask_path, self.dataset2name2idx
                    )
                    if "union" in text_label.lower():
                        continue
                    cur_label_list.append(mask_path)
                if len(cur_label_list) > 0:
                    filtered_image_paths.append(self.image_paths[i])
                    filtered_label_paths.append(cur_label_list)
            self.image_paths = filtered_image_paths
            self.label_paths = filtered_label_paths
            print(f"Filtered dataset to {len(self.image_paths)} images with single entity masks")
        
        flag_add_pathology = modality is None or 'pathology' in modality
        if pathology_data_dir is not None and flag_add_pathology:
            # add pathology data to the dataset
            print(f"Adding pathology data from {pathology_data_dir} to the dataset")
            self._add_pathology_data_(pathology_data_dir, mode)


    def _use_merged_masks_(self, dataset, data_dir):
        merged_dataset = {}
        orig_total_mask_cnt = sum([len(masks) for masks in dataset.values()])
        for image_path, mask_list in dataset.items():
            base_mask_name = '--'.join(mask_list[0].split('--')[:-1]).replace('masks/', '')
            mask_cls2idx_dict = {}
            merged_dataset[image_path] = []
            for p in mask_list:
                cls2idx = p.replace('.png', '').split('--')[-1].split('_')
                cls, idx = cls2idx[0], cls2idx[1]
                if cls not in mask_cls2idx_dict:
                    mask_cls2idx_dict[cls] = []
                mask_cls2idx_dict[cls].append(idx)
            
            for cls in mask_cls2idx_dict:
                if len(mask_cls2idx_dict[cls]) > 1:
                    mask_path = os.path.join('masks_merged', f"{base_mask_name}--{cls}_merged.png")
                else:
                    idx = mask_cls2idx_dict[cls][0]
                    mask_path = os.path.join('masks', f"{base_mask_name}--{cls}_{idx}.png")
                full_path = os.path.join(data_dir, mask_path)
                assert os.path.exists(full_path), f"Mask path {mask_path} does not exist"
                merged_dataset[image_path].append(mask_path)
        total_mask_cnt = sum([len(masks) for masks in merged_dataset.values()])
        print(f"Original total mask count: {orig_total_mask_cnt}, Merged total mask count: {total_mask_cnt}")
        return merged_dataset

    def _add_pathology_data_(self, patho_data_dir, mode='train'):
        patho_json = glob(os.path.join(patho_data_dir, "*/*.json"))
        for json_path in patho_json:
            dataset_name = json_path.split("/")[-2]
            split = json_path.split("/")[-1].split(".")[0]
            if split != mode:
                continue
            image_dir = os.path.join(patho_data_dir, dataset_name, f"{split}")
            mask_dir = os.path.join(patho_data_dir, dataset_name, f"{split}_mask")
            data = json.load(open(json_path, "r"))['annotations']
            image2mask = {}
            for item in data:
                image_path = os.path.join(image_dir, item['file_name'])
                mask_path = os.path.join(mask_dir, item['mask_file'])
                assert os.path.exists(image_path), f"Image path {image_path} does not exist"
                assert os.path.exists(mask_path), f"Mask path {mask_path} does not exist"
                if image_path not in image2mask:
                    image2mask[image_path] = []
                image2mask[image_path].append(mask_path)
            for image_path, mask_paths in image2mask.items():
                if image_path not in self.image_paths:
                    self.image_paths.append(image_path)
                    self.label_paths.append(mask_paths)
                else:
                    # if the image already exists, append the masks
                    idx = self.image_paths.index(image_path)
                    self.label_paths[idx].extend(mask_paths)
            print(f"Added {len(image2mask)} images from {dataset_name} {split} split to the dataset")
        print(f"Total images in the dataset after adding pathology data: {len(self.image_paths)}")
        
    def _get_pathology_text_(self, mask_path):
        mask_file = mask_path.split("/")[-1]
        annotation_str = mask_file.split("_")[-1].replace("+", ' ').replace('.png', '')
        return annotation_str

    def _get_image_modality_(self, index):
        if "UniBiomed" in self.image_paths[index]:
            return "pathology"
        image_path = self.image_paths[index]
        image_name = image_path.split("/")[-1]
        modality = image_name.split("--")[0]
        modality = modality.replace("x_ray", "x-ray")
        modality = modality.split("_")[0]
        return modality

    def __getitem__(self, index):
        """
        Returns a sample from the dataset.
        Args:
            index (int): Index of the sample.
        Returns:
            dict: A dictionary containing the sample data.
        """

        image_input = {}
        try:
            image = cv2.imread(self.image_paths[index])
            image = (image - self.pixel_mean) / self.pixel_std
        except:
            print(self.image_paths[index])

        h, w, _ = image.shape
        transforms = train_transforms(self.image_size, h, w)

        masks_list = []
        boxes_list = []
        point_coords_list, point_labels_list = [], []
        text_list = []
        text_embedding_list = []
        mask_path = random.choices(self.label_paths[index], k=self.mask_num)

        for m in mask_path:
            pre_mask = cv2.imread(m, 0)
            if pre_mask.max() == 255:
                pre_mask = pre_mask / 255

            try:
                augments = transforms(image=image, mask=pre_mask)
            except Exception as e:
                # resize the mask to image size
                pre_mask = cv2.resize(pre_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                assert (
                    pre_mask.shape == image.shape[:2]
                ), f"Mask shape {pre_mask.shape} does not match image shape {image.shape[:2]}"
                augments = transforms(image=image, mask=pre_mask)

            image_tensor, mask_tensor = augments["image"], augments["mask"].to(
                torch.int64
            )

            boxes = get_boxes_from_mask(mask_tensor)
            point_coords, point_label = init_point_sampling(mask_tensor, self.point_num)

            if 'UniBiomed' in m:
                # for UniBiomed dataset, the mask path contains the text label
                text_label = self._get_pathology_text_(m)
            else:
                text_label, instance = get_text_label_from_mask_path(
                    m, self.dataset2name2idx
                )
            # text_embedding = self.text2label_embedding.get(text_label, None)
            text_embedding = (torch.zeros((1, 768), dtype=torch.float))
            if self.detailed_text_prompt:
                text_label = transform_raw_class_label(text_label)
                # mask relative position in the image in terms of left/right, upper/lower, etc.
                if self.use_old_size_pos:
                    pre_mask_upper = pre_mask[: h // 2, :].sum()
                    pre_mask_lower = pre_mask[h // 2 :, :].sum()
                    pre_mask_left = pre_mask[:, : w // 2].sum()
                    pre_mask_right = pre_mask[:, w // 2 :].sum()

                    if random.random() < self.info_prob:
                        position_text = ""
                        if pre_mask_upper / (pre_mask_lower + 1e-3) > 1.5:
                            position_text += "upper "
                        elif pre_mask_lower / (pre_mask_upper + 1e-3) > 1.5:
                            position_text += "lower "
                        if pre_mask_left / (pre_mask_right + 1e-3) > 1.5:
                            if "left" not in text_label:
                                position_text += "left "
                        elif pre_mask_right / (pre_mask_left + 1e-3) > 1.5:
                            if "right" not in text_label:
                                position_text += "right "
                        if position_text == "":
                            position_text = "center "
                        text_label = position_text + text_label
                    # mask relative size in the image in terms of small/medium/large
                    if random.random() < self.info_prob:
                        pre_mask_size = pre_mask.sum()
                        size_text = ""
                        if pre_mask_size < 0.01 * h * w:
                            size_text = "very tiny size "
                        elif pre_mask_size < 0.05 * h * w:
                            size_text = "tiny size "
                        elif pre_mask_size < 0.1 * h * w:
                            size_text = "small size "
                        elif pre_mask_size < 0.3 * h * w:
                            size_text = "medium size "
                        elif pre_mask_size < 0.6 * h * w:
                            size_text = "large size "
                        else:
                            size_text = "very large size "
                        text_label = size_text + text_label
                else:
                    if random.random() < self.info_prob:
                        y_centroid, x_centroid = np.where(pre_mask > 0)
                        x_center = int(np.mean(x_centroid))
                        y_center = int(np.mean(y_centroid))
                        # first deal with left and right within the entity name
                        position_text = ''
                        if 'upper' in text_label:
                            position_text += 'upper '
                            text_label = text_label.replace('upper', '').strip()
                        elif 'lower' in text_label:
                            position_text += 'lower '
                            text_label = text_label.replace('lower', '').strip()
                        elif y_center < 0.4 * h:
                            position_text += 'upper '
                        elif y_center > 0.6 * h:
                            position_text += 'lower '
                        if 'left' in text_label:
                            position_text += 'left '
                            text_label = text_label.replace('left', '').strip()
                        elif 'right' in text_label:
                            position_text += 'right '
                            text_label = text_label.replace('right', '').strip()
                        elif x_center < 0.4 * w:
                            position_text += 'left '
                        elif x_center > 0.6 * w:
                            position_text += 'right '
                        if position_text == '':
                            position_text = 'center '
                        position_text = position_text
                        text_label = position_text + text_label
                    if random.random() < self.info_prob:
                        pre_mask_size = pre_mask.sum()
                        roi_ratio = pre_mask_size / (h * w)
                        if roi_ratio < 0.1:
                            size_text = 'small size '
                        elif roi_ratio < 0.5:
                            size_text = 'medium size '
                        else:
                            size_text = 'large size '
                        text_label = size_text + text_label

            text_label = text_label.replace(
                "_", " "
            ).strip()  # replace spaces with underscores for consistency

            masks_list.append(mask_tensor)
            boxes_list.append(boxes)
            point_coords_list.append(point_coords)
            point_labels_list.append(point_label)
            text_embedding_list.append(text_embedding)
            text_list.append(text_label)

        mask = torch.stack(masks_list, dim=0)
        boxes = torch.stack(boxes_list, dim=0)
        point_coords = torch.stack(point_coords_list, dim=0)
        point_labels = torch.stack(point_labels_list, dim=0)
        text_embedding = torch.stack(text_embedding_list, dim=0)

        image_modality = self._get_image_modality_(index)
        image_modality = [
            image_modality
        ] * self.mask_num  # repeat the modality for each mask

        image_input["image"] = image_tensor.unsqueeze(0)
        image_input["label"] = mask.unsqueeze(1)
        image_input["boxes"] = boxes
        image_input["point_coords"] = point_coords
        image_input["point_labels"] = point_labels
        image_input["text"] = text_list
        image_input["text_embedding"] = text_embedding
        image_input["image_modality"] = image_modality

        image_name = self.image_paths[index].split("/")[-1]
        if self.requires_name:
            image_input["name"] = image_name
            return image_input
        else:
            return image_input

    def __len__(self):
        return len(self.image_paths)


def stack_dict_batched(batched_input):
    out_dict = {}
    for k, v in batched_input.items():
        if isinstance(v, list):
            out_dict[k] = []
            for item in v:
                out_dict[k].extend(item)
        else:
            out_dict[k] = v.reshape(-1, *v.shape[2:])
    return out_dict


if __name__ == "__main__":
    train_dataset = TrainingDataset(
        os.environ.get("CARE_SAMED2D_DATA", "data/SA-Med2D/raw/MeCoVQA/SAMed2Dv1"),
        image_size=256,
        mode="train",
        requires_name=True,
        point_num=1,
        mask_num=5,
    )
    print("Dataset:", len(train_dataset))
    train_batch_sampler = DataLoader(
        dataset=train_dataset, batch_size=2, shuffle=True, num_workers=4
    )
    for i, batched_image in enumerate(tqdm(train_batch_sampler)):
        batched_image = stack_dict_batched(batched_image)
        print(
            batched_image["image"].shape,
            batched_image["label"].shape,
            batched_image["text_embedding"].shape,
        )
