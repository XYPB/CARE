from open_r1.vlm_modules.vlm_module import VLMBaseModule
from typing import List, Optional, Tuple, Union, Any, Dict
from transformers import AutoModel, AutoProcessor, AutoConfig
import os
import torch
import types
import torchvision.transforms as T
import numpy as np
from PIL import Image
from torch.nn import CrossEntropyLoss
from torchvision.transforms.functional import InterpolationMode
from transformers.feature_extraction_sequence_utils import BatchFeature
from transformers.modeling_outputs import CausalLMOutputWithPast
from sentence_transformers import SentenceTransformer
from scipy.optimize import linear_sum_assignment

IMG_START_TOKEN='<img>'
IMG_END_TOKEN='</img>'
IMG_CONTEXT_TOKEN='<IMG_CONTEXT>'

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class_name2category = {
    "kidney left": "organ",
    "kidney right": "organ",
    "left kidney": "organ",
    "right kidney": "organ",
    "kidney": "organ",
    "liver": "organ",
    "lung left": "organ",
    "lung right": "organ",
    "left lung": "organ",
    "right lung": "organ",
    "lung": "organ",
    "lung lower lobe right": "organ",
    "lung lower lobe left": "organ",
    "lung upper lobe left": "organ",
    "lung upper lobe right": "organ",
    "lung middle lobe right": "organ",
    "heart": "organ",
    "prostate": "organ",
    "prostate and uterus": "organ",
    "pancreas": "organ",
    "stomach": "organ",
    "esophagus": "organ",
    "colon": "organ",
    "intestine": "organ",
    "duodenum": "organ",
    "rectum": "organ",
    "urinary bladder": "organ",
    "bladder": "organ",
    "spleen": "organ",
    "uterus": "organ",
    "gallbladder": "organ",
    "adrenal": "organ",
    "adrenal gland left": "organ",
    "adrenal gland right": "organ",
    "left parotid gland": "organ",
    "brain": "organ",
    "left eye": "organ",
    "right eye": "organ",
    "small bowel": "organ",
    "vertebrae T8": "anatomical structure",
    "vertebrae T10": "anatomical structure",
    "vertebrae T11": "anatomical structure",
    "vertebrae T12": "anatomical structure",
    "vertebrae T13": "anatomical structure",
    "vertebrae T9": "anatomical structure",
    "vertebrae T7": "anatomical structure",
    "vertebrae T6": "anatomical structure",
    "vertebrae T5": "anatomical structure",
    "vertebrae T4": "anatomical structure",
    "vertebrae T3": "anatomical structure",
    "vertebrae T2": "anatomical structure",
    "vertebrae T1": "anatomical structure",
    "vertebrae L5": "anatomical structure",
    "vertebrae L4": "anatomical structure",
    "vertebrae L3": "anatomical structure",
    "vertebrae L2": "anatomical structure",
    "vertebrae L1": "anatomical structure",
    "vertebrae L6": "anatomical structure",
    "vertebrae C7": "anatomical structure",
    "vertebrae C6": "anatomical structure",
    "vertebrae C5": "anatomical structure",
    "vertebrae C4": "anatomical structure",
    "vertebrae C3": "anatomical structure",
    "vertebrae C2": "anatomical structure",
    "vertebrae C1": "anatomical structure",
    "lumbar vertebra": "anatomical structure",
    "rib right 1": "anatomical structure",
    "rib right 2": "anatomical structure",
    "rib right 3": "anatomical structure",
    "rib right 4": "anatomical structure",
    "rib right 5": "anatomical structure",
    "rib right 6": "anatomical structure",
    "rib right 7": "anatomical structure",
    "rib right 8": "anatomical structure",
    "rib right 9": "anatomical structure",
    "rib right 10": "anatomical structure",
    "rib right 11": "anatomical structure",
    "rib right 12": "anatomical structure",
    "rib left 1": "anatomical structure",
    "rib left 2": "anatomical structure",
    "rib left 3": "anatomical structure",
    "rib left 4": "anatomical structure",
    "rib left 5": "anatomical structure",
    "rib left 6": "anatomical structure",
    "rib left 7": "anatomical structure",
    "rib left 8": "anatomical structure",
    "rib left 9": "anatomical structure",
    "rib left 10": "anatomical structure",
    "rib left 11": "anatomical structure",
    "rib left 12": "anatomical structure",
    "humerus right": "anatomical structure",
    "humerus left": "anatomical structure",
    "femur right": "anatomical structure",
    "femur left": "anatomical structure",
    "head of femur right": "anatomical structure",
    "head of femur left": "anatomical structure",
    "scapula left": "anatomical structure",
    "scapula right": "anatomical structure",
    "clavicula left": "anatomical structure",
    "clavicula right": "anatomical structure",
    "sacrum": "anatomical structure",
    "hip left": "anatomical structure",
    "hip right": "anatomical structure",
    "left mandible": "anatomical structure",
    "right mandible": "anatomical structure",
    "mandible": "anatomical structure",
    "bone": "anatomical structure",
    "brainstem": "anatomical structure",
    "left temporal lobes": "anatomical structure",
    "optic disc": "anatomical structure",
    "optic cup": "anatomical structure",
    "optic disc and cup": "anatomical structure",
    "left optical nerve": "anatomical structure",
    "nerve": "anatomical structure",
    "spinal cord": "anatomical structure",
    "matter tracts": "anatomical structure",
    "left lens": "anatomical structure",
    "left middle ear": "anatomical structure",
    "right middle ear": "anatomical structure",
    "right inner ear": "anatomical structure",
    "left inner ear": "anatomical structure",
    "airway": "anatomical structure",
    "trachea": "anatomical structure",
    "lung vessel": "anatomical structure",
    "pulmonary artery": "anatomical structure",
    "aorta": "anatomical structure",
    "heart ascending aorta": "anatomical structure",
    "inferior vena cava": "anatomical structure",
    "iliac artery left": "anatomical structure",
    "iliac artery right": "anatomical structure",
    "iliac vena left": "anatomical structure",
    "iliac vena right": "anatomical structure",
    "portal vein and splenic vein": "anatomical structure",
    "portal vein": "anatomical structure",
    "splenic vein": "anatomical structure",
    "carotid vessel wall": "anatomical structure",
    "hepatic vessels": "anatomical structure",
    "heart ventricle left": "anatomical structure",
    "heart ventricle right": "anatomical structure",
    "heart right ventricle blood cavity": "anatomical structure",
    "heart left ventricle blood cavity": "anatomical structure",
    "heart right atrium blood cavity": "anatomical structure",
    "heart left atrium blood cavity": "anatomical structure",
    "heart atrium right": "anatomical structure",
    "heart atrium left": "anatomical structure",
    "heart blood pool": "anatomical structure",
    "heart myocardium": "anatomical structure",
    "heart myocardium left": "anatomical structure",
    "heart left ventricular myocardium": "anatomical structure",
    "gluteus maximus left": "anatomical structure",
    "gluteus maximus right": "anatomical structure",
    "gluteus medius left": "anatomical structure",
    "gluteus medius right": "anatomical structure",
    "gluteus minimus left": "anatomical structure",
    "gluteus minimus right": "anatomical structure",
    "iliopsoas left": "anatomical structure",
    "iliopsoas right": "anatomical structure",
    "autochthon left": "anatomical structure",
    "autochthon right": "anatomical structure",
    "prostate peripheral zone": "anatomical structure",
    "prostate transition zone": "anatomical structure",
    "face": "anatomical structure",
    "anatomical structures": "anatomical structure",
    "no reflow": "anomaly",
    "lung infections": "anomaly",
    "intracranial hemorrhage": "anomaly",
    "covid-19": "anomaly",
    "pathological myopia": "anomaly",
    "non enhancing tumor": "anomaly",
    "enhancing tumor": "anomaly",
    "kidney tumor": "anomaly",
    "hepatic tumor": "anomaly",
    "liver tumor": "anomaly",
    "pancreatic tumor mass": "anomaly",
    "brain tumor": "anomaly",
    "prostate cancer": "anomaly",
    "lung cancer": "anomaly",
    "colon cancer primaries": "anomaly",
    "vestibular schwannoma": "anomaly",
    "pulmonary embolism": "anomaly",
    "pneumonia": "anomaly",
    "pneumothorax": "anomaly",
    "necrosis": "anomaly",
    "ulcer": "anomaly",
    "edema": "anomaly",
    "lesion": "anomaly",
    "benign or malignant lesion": "anomaly",
    "multiple sclerosis lesion": "anomaly",
    "ischemic stroke lesion": "anomaly",
    "COVID lesion": "anomaly",
    "myocardial infarction": "anomaly",
    "lung node": "anomaly",
    "kidney cyst": "anomaly",
    "skull defect": "anomaly",
    "polyp": "anomaly",
    "polyps": "anomaly",
    "surgical instrument": "device",
    "rigid shaft": "device",
    "articulated wrist": "device",
    "claspers": "device",
    "claspers and articulated wrist": "device",
    "articulated wrist and claspers": "device",
    "rigid shaft and claspers": "device",
    "rigid shaft and articulated wrist": "device",
    "articulated wrist and claspers and claspers": "device",
    "rigid shaft and articulated wrist and articulated wrist": "device",
    "rigid shaft and articulated wrist and claspers": "device",
    "rigid shaft and articulated wrist and claspers and claspers": "device",
    "claspers and articulated wrist and articulated wrist": "device",
    "articulated wrist and rigid shaft and rigid shaft": "device",
    "no entity": "no entity",
}
all_classes = list(class_name2category.keys())
all_classes = [cls.lower().strip() for cls in all_classes]  # Normalize class names
all_classes_str = '{' + ', '.join(all_classes) + '}'

class InternVLModule(VLMBaseModule):
    def __init__(self):
        super().__init__()
        self.conv_template = None
        self.num_image_token = None

    def get_vlm_key(self):
        return "internvl"
        
    def get_model_class(self, model_id: str, model_init_kwargs: dict):
        assert "InternVL" in model_id or "internvl" in model_id, f"model_id must contain 'InternVL', but got {model_id}"
        self.model_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        # The model class of InternVL when being mapped has been determined by its config
        model_cls = AutoModel
        # InternVL should be inputted with "trust_remote_code=True"
        model_init_kwargs["trust_remote_code"] = True
        # "use_cache" should be removed
        model_init_kwargs.pop("use_cache", None)
        # "flash_attention_2" should be modified to "use_flash_attn" in InternVL
        if "flash_attention_2" in model_init_kwargs.get("attn_implementation", ""):
            model_init_kwargs["use_flash_attn"] = True
            model_init_kwargs.pop("attn_implementation")
        return model_cls

    def post_model_init(self, model, processing_class):
        self.conv_template = model.conv_template if self.conv_template is None else self.conv_template
        self.num_image_token = model.num_image_token if self.num_image_token is None else self.num_image_token
        img_context_token_id = processing_class.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        model.img_context_token_id = img_context_token_id
        
        # internvl3 only forward patch
        # to accept input_embeds in the forward pass
        print("---------- Patching InternVL model forward method to accept input_embeds...")
        model.forward = types.MethodType(forward_patch, model)
    
    def is_embeds_input(self):
        return True

    def get_processing_class(self):
        return AutoProcessor
    
    def get_eos_token_id(self, processing_class):
        eos_token_id = processing_class.convert_tokens_to_ids(self.conv_template.sep.strip())
        return eos_token_id
        
    def get_vision_modules_keywords(self):
        return ['vision_model']

    def get_custom_multimodal_keywords(self):
        return ['pixel_values', 'image_flags']
    
    def get_non_generate_params(self):
        return ['image_flags']

    def get_custom_processing_keywords(self):
        return [('None', 'max_anyres_num')]

    def prepare_prompt(self, processing_class, inputs: dict[str, Union[torch.Tensor, Any]]):
        prompts_text = []
        for example in inputs:
            template = self.conv_template.copy()
            conversation_list = example["prompt"]
            system_message = extract_system_message(conversation_list)
            if system_message is not None:
                template.system_message = system_message
            
            processed_list = process_conversation_list(conversation_list, system_message)
            for i, processed_item in enumerate(processed_list):
                if i % 2 == 0:
                    template.append_message(template.roles[0], processed_item)
                else:
                    template.append_message(template.roles[1], processed_item)
            if len(processed_list) % 2 == 1:
                template.append_message(template.roles[1], None)
            query = template.get_prompt()
            prompts_text.append(query)
        return prompts_text
    
    def prepare_model_inputs(self, processing_class, prompts_text, images, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False):
        # Process images
        full_pixel_values = []
        num_patches_list = []
        for img in images:
            pixel_values = self._load_image(img, input_size=self.model_config.vision_config.image_size, max_num=processing_class.max_anyres_num)
            full_pixel_values.append(pixel_values)
            num_patches_list.append(pixel_values.shape[0])
        full_pixel_values = torch.cat(full_pixel_values, dim=0)
        
        # Process prompts
        queries = []
        image_idx = 0
        for query in prompts_text:
            while "<image>" in query:
                num_patches = num_patches_list[image_idx]
                image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
                query = query.replace("<image>", image_tokens, 1)
                image_idx += 1
            queries.append(query)
        assert image_idx == len(num_patches_list)
        
        model_inputs = processing_class(
            queries,
            return_tensors=return_tensors,
            padding=padding,
            padding_side=padding_side,
            add_special_tokens=add_special_tokens,
        )
        model_inputs["pixel_values"] = full_pixel_values
        # Only support pure-image data currently (each sample should contain the image)
        model_inputs['image_flags'] = torch.ones(full_pixel_values.shape[0], dtype=torch.long)
        
        model_inputs = BatchFeature(data=model_inputs)

        return model_inputs

    def _load_image(self, image: Image.Image, input_size: int=448, max_num:int=12):
        transform = build_transform(input_size=input_size)
        images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)
        return pixel_values
    
    @staticmethod
    def get_question_template(task_type: str):
        match task_type:
            case "yes_no":
                return "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags. Your final answer should be a single word, either Yes or No, enclosed in <answer> tag."
            case "closed_answer":
                return "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags."
            case "closed_llm_answer":
                return "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags."
            case "mcq":
                return "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags. The answer should be a single letter (A, B, C, or D) representing the correct option. The options are provided in the question text, and the answer should be enclosed in <answer> tags."
            case "roi_proposal_bbox":
                # return "{Question} Do not answering the given question directly, please please first output the thinking process in <think> </think> tags and return the region of interests (ROIs) in the image that is relevant to the question in <answer> </answer> tags. The ROI should be a JSON object that includes the bounding box coordinate of the ROI, with the following format: <action>{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"TEXT_LABEL_OF_ROI\"}</action>. Each ROI should be wrapped with the <action> </action> tags. The bounding box is normalized from 0 to 999 and (x1, y1) represent the top left corner while (x2, y2) represent the bottom right corner. If you cannot find a relevant region, return an empty JSON object {}."
                return "{Question} Do not answering the given question directly, please please first output the thinking process in <think> </think> tags and return the region of interests (ROIs) in the image that is relevant to the question in <answer> </answer> tags. The ROI should be a bounding box in the form of [x1, y1, x2, y2]. The bounding box is normalized from 0 to 999 and (x1, y1) represent the top left corner while (x2, y2) represent the bottom right corner."
            case "roi_proposal_tool":
                # return "{Question} Do not answering the given question directly, please first output the thinking process in <think> </think> tags and return the region of interests (ROIs) in the image that is relevant to the question in <answer> </answer> tags. The ROI should be a JSON object that used to call a segmentation tool, with the following format: <action>{\"name\": \"segmentation_tool\", \"arguments\": {\"prompt\": \"ENTITY_NAME\"}</action>. prompt is a few words description of the ROI's name, like \"very tiny size lower right claspers\". Each ROI should be wrapped with the <action> </action> tags. There might be multiple tool calls needed for each question. If you cannot find a relevant region, return an empty JSON object {}."
                return "{Question} Reply with exactly two tags: <think>your think process</think> then final answer in <answer>[SIZE, POSITION, NAME],…</answer>; each answer tuple with SIZE from {very tiny size, tiny size, small size, medium size, large size, very large size} and POSITION from {upper, lower, left, right, center, upper left, upper right, lower left, lower right} followed by an entity NAME; propose 1 to 5 most relevant ROIs based on the question-do not answer the question directly."
            case "roi_proposal_tool_candidate":
                return "Reply with exactly two tags: <think>your think process</think> then final answer in <answer>[SIZE, POSITION, NAME],…</answer>; each answer tuple with SIZE from {small size, medium size, large size} and POSITION from {upper, lower, left, right, center, upper left, upper right, lower left, lower right} followed by an entity NAME selected from {all_classes_str};\n propose 1 to 5 most relevant ROIs based on the question-do not answer the question directly. Question:\n {Question} ".replace("{all_classes_str}", all_classes_str)
            case "rp_medsynth_omni":
                return "Reply with exactly two tags: <think>your think process</think> then final answer in <answer>[ROI_NAME],…</answer>; each answer tuple contains an entity ROI_NAME. \nAnswer [no entity] if no specific ROI can be found in the image. \nPropose 1 to 5 most relevant ROIs based on the question-do not answer the question directly. Question:\n {Question}"
            case "rp_medsynth_omni_candidate":
                return "Reply with exactly two tags: <think>your think process</think> then final answer in <answer>[ROI_NAME],…</answer>; each answer tuple contains an entity ROI_NAME selected from {all_classes_str}. \nAnswer [no entity] if no specific ROI can be found in the image. \nPropose 1 to 5 most relevant ROIs based on the question-do not answer the question directly. Question:\n {Question} ".replace("{all_classes_str}", all_classes_str)
            case "roi_proposal_tool_clean":
                return "{Question} Reply with exactly two tags: <think>your think process</think> then final answer in <answer>[SIZE, POSITION, NAME],…</answer>; each answer tuple with SIZE from {small size, medium size, large size} and POSITION from {upper, lower, left, right, center, upper left, upper right, lower left, lower right} followed by an entity NAME; propose 1 to 5 most relevant ROIs based on the question-do not answer the question directly."
            case "visual_clue_selection":
                return "{Question} Reply with exactly two tags: <think>your reasoning process</think> then final answer in <answer>[CLUE1, CLUE2, ...]</answer>; each clue should be from {zoom_in, mask, global}; select 1 to 3 most relevant visual clues based on the question and image content. zoom_in provides more visual details, mask provides position and size information, global focus on the image overview."
            case "visual_clue_selection_single":
                return "{Question} Reply with exactly two tags: <think>your reasoning process</think> then final answer in <answer>[CLUE]</answer>; the visual clue should be from {zoom_in, mask, global}; select the most relevant visual clue based on the question and image content.\nzoom_in provides more visual details, mask provides position and size information, global focus on the image overview."
            case "visual_clue_selection_single_rand":
                return "{Question} Reply with exactly two tags: <think>your reasoning process</think> then final answer in <answer>[CLUE]</answer>; the visual clue should be from {zoom_in, mask, global}; select the most relevant visual clue based on the question and image content.\nzoom_in provides more visual details, mask provides position and size information, global focus on the image overview."
            case _:
                return "{Question} First output the thinking process in <think> </think> tags and then output the final answer in <answer> </answer> tags."
    
    @staticmethod
    def format_reward_rec(completions, **kwargs):
        """Check if the InternVL model output matches a specific format."""
        import re
        import os
        from datetime import datetime
        pattern = r"<think>.*?</think>\s*<answer>.*?\[\d+,\s*\d+,\s*\d+,\s*\d+\].*?</answer>"
        completion_contents = [completion[0]["content"] for completion in completions]
        matches = [re.search(pattern, content, re.DOTALL) is not None for content in completion_contents]
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, match in zip(completion_contents, matches):
                    f.write(f"Content: {content}\n")
                    f.write(f"Has format: {bool(match)}\n")
        return [1.0 if match else 0.0 for match in matches]
        
    @staticmethod
    def iou_reward(completions, solution, **kwargs):
        """Calculate IoU reward between predicted bounding box from InternVL model and ground truth bounding box."""
        """Adopt soft iou reward here"""
        import re
        import os
        import json
        from datetime import datetime
        def iou(box1, box2):
            inter_x1 = max(box1[0], box2[0])
            inter_y1 = max(box1[1], box2[1])
            inter_x2 = min(box1[2]-1, box2[2]-1)
            inter_y2 = min(box1[3]-1, box2[3]-1)
            if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                inter = (inter_x2-inter_x1+1)*(inter_y2-inter_y1+1)
            else:
                inter = 0
            union = (box1[2]-box1[0])*(box1[3]-box1[1]) + (box2[2]-box2[0])*(box2[3]-box2[1]) - inter
            return float(inter)/union
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        answer_tag_pattern = r'<answer>(.*?)</answer>'
        bbox_pattern = r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)]'
        for content, sol in zip(contents, solution):
            sol = re.findall(answer_tag_pattern, sol, re.DOTALL)[-1]
            sol = json.loads(sol.strip())
            reward = 0.0
            # Try symbolic verification first
            try:
                content_answer_match = re.search(answer_tag_pattern, content, re.DOTALL)
                if content_answer_match:
                    content_answer = content_answer_match.group(1).strip()
                    bbox_match = re.search(bbox_pattern, content_answer)
                    if bbox_match:
                        bbox = [int(bbox_match.group(1)), int(bbox_match.group(2)), int(bbox_match.group(3)), int(bbox_match.group(4))]
                        reward = iou(bbox, sol)
            except Exception:
                pass  # Continue to next verification method if this fails
                    
            rewards.append(reward)
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path")[0] if "image_path" in kwargs else None
                problem = kwargs.get("problem")[0]
                if reward <= 1.0:  # this condition can be changed for debug
                    with open(log_path, "a", encoding='utf-8') as f:
                        f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                        f.write(f"image_path: {image_path}\n")
                        f.write(f"problem: {problem}\n")
                        f.write(f"Content: {content}\n")
                        f.write(f"Solution: {sol}\n") 
        return rewards
    
    
    @staticmethod
    def format_reward_roi_proposal_bbox(completions, solution, **kwargs):
        """
        Target format looks like this:
            <think>...</think>
            <answer><action>{\"bbox_2d\": [562, 194, 717, 458], \"label\": \"enhancing tumor\"}</action><action>{\"bbox_2d\": [596, 258, 633, 348], \"label\": \"non enhancing tumor\"}</action><action>{\"bbox_2d\": [475, 310, 750, 626], \"label\": \"edema\"}</action></answer>
        """
        import re
        import os
        from datetime import datetime
        general_format_pattern = r"<think>.*?</think>\s*<answer>(.*?)</answer>"
        action_pattern = r"<action>(.*?)</action>"
        bbox_pattern = r"\{\"bbox_2d\": \[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\],\s*\"label\": \"(.*?)\"\}"
        completion_contents = [completion[0]["content"] for completion in completions]
        
        # get count of actions in the gt
        # gt_action_cnt = [len(re.findall(action_pattern, sol)) for sol in solution]
        
        general_format_matches = [re.search(general_format_pattern, content, re.DOTALL) for content in completion_contents]
        general_format_reward = [1.0 if match else 0.0 for match in general_format_matches]
        content_action_wise_matches = []
        # action_wise_cnt_reward = []
        for content in completion_contents:
            action_wise_matches = []
            action_matches = re.findall(action_pattern, content, re.DOTALL)
            # if len(action_matches) != gt_cnt:
            #     gap_ratio = abs(len(action_matches) - gt_cnt) / len(action_matches)
            #     action_wise_cnt_reward.append(1 - gap_ratio)
            for action in action_matches:
                bbox_matches = [re.search(bbox_pattern, action, re.DOTALL) for action in action_matches]
                if all(bbox_match is not None for bbox_match in bbox_matches):
                    action_wise_matches.append(1.0)
                else:
                    action_wise_matches.append(0.0)
            content_action_wise_matches.append(sum(action_wise_matches) / len(action_wise_matches) if action_wise_matches else 0.0)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, general_match, action_match in zip(completion_contents, general_format_matches, content_action_wise_matches):
                    f.write(f"Content: {content}\n")
                    f.write(f"Has general format: {bool(general_match)}\n")
                    f.write(f"Action-wise match: {action_match}\n")
        return [general * action for general, action in zip(general_format_reward, content_action_wise_matches)]
    
    @staticmethod
    def iou_reward_roi_proposal_bbox(completions, solution, **kwargs):
        """
        Calculate IoU reward between predicted bounding boxes from InternVL model and ground truth bounding boxes.
        The solution is expected to be a list of dictionaries with keys 'bbox_2d' and 'label'.
        """
        import re
        import os
        import json
        from datetime import datetime
        
        def iou(box1, box2):
            inter_x1 = max(box1[0], box2[0])
            inter_y1 = max(box1[1], box2[1])
            inter_x2 = min(box1[2]-1, box2[2]-1)
            inter_y2 = min(box1[3]-1, box2[3]-1)
            if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                inter = (inter_x2-inter_x1+1)*(inter_y2-inter_y1+1)
            else:
                inter = 0
            union = (box1[2]-box1[0])*(box1[3]-box1[1]) + (box2[2]-box2[0])*(box2[3]-box2[1]) - inter
            return float(inter)/union
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        action_pattern = r"<action>(.*?)</action>"
        bbox_pattern = r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]"
        solution_action_list = [re.findall(action_pattern, sol) for sol in solution]
        solution_action_list_json = [[json.loads(action.strip()) for action in actions] for actions in solution_action_list]
        
        for content, sol in zip(contents, solution_action_list_json):
            sol_bboxes = [item['bbox_2d'] for item in sol]
            sol_labels = [item['label'] for item in sol]
            reward = 0.0
            # Try symbolic verification first
            try:
                bbox_matches = re.findall(bbox_pattern, content)
                if bbox_matches:
                    content_bboxes = []
                    content_labels = []
                    for bbox_match in bbox_matches:
                        bbox = [int(bbox_match[0]), int(bbox_match[1]), int(bbox_match[2]), int(bbox_match[3])]
                        content_bboxes.append(bbox)
                        # Extract label if available
                        label_search = re.search(r'\"label\":\s*\"(.*?)\"', content)
                        if label_search:
                            content_labels.append(label_search.group(1).strip())
                        else:
                            content_labels.append("unknown")
                    # print(content_bboxes, "####", sol_bboxes)
                    if content_bboxes:
                        # Calculate IoU for each predicted bbox with each ground truth bbox
                        iou_scores = [max(iou(pred_bbox, gt_bbox) for gt_bbox in sol_bboxes) for pred_bbox in content_bboxes]
                        # print(iou_scores)
                        reward = sum(iou_scores) / len(iou_scores) if iou_scores else 0.0
                        
                        label_match = [1.0 if content_labels[i] in sol_labels else 0.0 for i in range(len(content_labels))]
                        label_reward = sum(label_match) / len(content_labels) if label_match else 0.0
            except Exception:
                pass
            rewards.append(reward)
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path")[0] if "image_path" in kwargs else None
                problem = kwargs.get("problem")[0]
                if reward <= 1.0:  # this condition can be changed for debug
                    with open(log_path, "a", encoding='utf-8') as f:
                        f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                        f.write(f"image_path: {image_path}\n")
                        f.write(f"problem: {problem}\n")
                        f.write(f"Content: {content}\n")
                        f.write(f"Solution: {sol}\n")
        return rewards
    
    @staticmethod
    def format_reward_roi_proposal_tool(completions, **kwargs):
        """
        Check if the InternVL model output matches a specific format for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[SIZE, POSITION, NAME],…</answer>
        """
        import re
        import os
        from datetime import datetime
        size_candidates = set(['very tiny size', 'tiny size', 'small size', 'medium size', 'large size', 'very large size'])
        position_candidates = set(['upper', 'lower', 'left', 'right', 'center', 'upper left', 'upper right', 'lower left', 'lower right'])
        general_format_pattern = r"<think>.*?</think>\s*<answer>(.*?)</answer>"
        prompt_content_pattern = r"\[(.*?)\]"
        completion_contents = [completion[0]["content"] for completion in completions]
        
        rewards = []
        for content in completion_contents:
            # first look for answer tag
            general_format_match = re.search(general_format_pattern, content, re.DOTALL)
            reward = 0.0
            if general_format_match:
                # then look for prompt content
                answer_content = general_format_match.group(1).strip()
                prompt_matches = re.findall(prompt_content_pattern, answer_content, re.DOTALL)
                if prompt_matches:
                    # Check if all prompts are in the expected format
                    # Check if there are any other content in the answer tag
                    answer_content = answer_content.replace('[', '').replace(']', '').strip()
                    for prompt in prompt_matches:
                        answer_content = answer_content.replace(prompt, "").strip()
                    answer_content = answer_content.replace(" ", "").replace(',', '')
                    if answer_content:
                        # has prompt, but not in the expected format
                        reward = 0.2
                        rewards.append(reward)
                        # print(f"Answer content has unexpected format: {answer_content}")
                        continue
                    matched_cnt = 0
                    for prompt in prompt_matches:
                        prompt = prompt.strip()
                        prompt = prompt.lower().replace("_", "")
                        prompt = prompt.replace("\"", "")
                        # split by comma and strip each part
                        prompt_parts = [part.strip() for part in prompt.split(",")]
                        if len(prompt_parts) == 3:
                            size, position, name = prompt_parts
                            # check if size and position are in the expected format
                            if (size in size_candidates and position in position_candidates):
                                matched_cnt += 1
                    if matched_cnt > 0:
                        reward = matched_cnt / len(prompt_matches)  # reward is the ratio of matched prompts
                    else:
                        # has prompt, but not in the expected format
                        reward = 0.2
                else:
                    reward = 0.1 # no prompt content, but has answer tag

            rewards.append(reward)

        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, reward in zip(completion_contents, rewards):
                    f.write(f"Content: {content}\n")
                    f.write(f"Reward: {reward}\n")
                    f.write("----------------------------------\n")
        # print(f"Format reward for ROI proposal tool: {rewards}")
        return rewards
    
    
    @staticmethod
    def format_reward_roi_proposal_tool_clean(completions, **kwargs):
        """
        Check if the InternVL model output matches a specific format for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[SIZE, POSITION, NAME],…</answer>
        """
        import re
        import os
        from datetime import datetime
        size_candidates = set(['small size', 'medium size', 'large size'])
        position_candidates = set(['upper', 'lower', 'left', 'right', 'center', 'upper left', 'upper right', 'lower left', 'lower right'])
        general_format_pattern = r"<think>.*?</think>\s*<answer>(.*?)</answer>"
        prompt_content_pattern = r"\[(.*?)\]"
        completion_contents = [completion[0]["content"] for completion in completions]
        
        rewards = []
        for content in completion_contents:
            # first look for answer tag
            general_format_match = re.search(general_format_pattern, content, re.DOTALL)
            reward = 0.0
            if general_format_match:
                # then look for prompt content
                answer_content = general_format_match.group(1).strip()
                prompt_matches = re.findall(prompt_content_pattern, answer_content, re.DOTALL)
                if prompt_matches:
                    # Check if all prompts are in the expected format
                    # Check if there are any other content in the answer tag
                    answer_content = answer_content.replace('[', '').replace(']', '').strip()
                    for prompt in prompt_matches:
                        answer_content = answer_content.replace(prompt, "").strip()
                    answer_content = answer_content.replace(" ", "").replace(',', '')
                    if answer_content:
                        # has prompt, but not in the expected format
                        reward = 0.2
                        rewards.append(reward)
                        # print(f"Answer content has unexpected format: {answer_content}")
                        continue
                    matched_cnt = 0
                    for prompt in prompt_matches:
                        prompt = prompt.strip()
                        prompt = prompt.lower().replace("_", "")
                        prompt = prompt.replace("\"", "")
                        # split by comma and strip each part
                        prompt_parts = [part.strip() for part in prompt.split(",")]
                        if len(prompt_parts) == 3:
                            size, position, name = prompt_parts
                            # check if size and position are in the expected format
                            if (size in size_candidates and position in position_candidates):
                                matched_cnt += 1
                    if matched_cnt > 0:
                        reward = matched_cnt / len(prompt_matches)  # reward is the ratio of matched prompts
                    else:
                        # has prompt, but not in the expected format
                        reward = 0.2
                else:
                    reward = 0.1 # no prompt content, but has answer tag

            rewards.append(reward)

        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, reward in zip(completion_contents, rewards):
                    f.write(f"Content: {content}\n")
                    f.write(f"Reward: {reward}\n")
                    f.write("----------------------------------\n")
        # print(f"Format reward for ROI proposal tool: {rewards}")
        return rewards
    
    
    @staticmethod
    def format_reward_roi_proposal_tool_candidate(completions, **kwargs):
        """
        Check if the InternVL model output matches a specific format for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[SIZE, POSITION, NAME],…</answer>
        """
        import re
        import os
        from datetime import datetime
        size_candidates = set(['small size', 'medium size', 'large size'])
        position_candidates = set(['upper', 'lower', 'left', 'right', 'center', 'upper left', 'upper right', 'lower left', 'lower right'])
        general_format_pattern = r"<think>.*?</think>\s*<answer>(.*?)</answer>"
        prompt_content_pattern = r"\[(.*?)\]"
        completion_contents = [completion[0]["content"] for completion in completions]
        
        rewards = []
        for content in completion_contents:
            # first look for answer tag
            general_format_match = re.search(general_format_pattern, content, re.DOTALL)
            reward = 0.0
            if general_format_match:
                # then look for prompt content
                answer_content = general_format_match.group(1).strip()
                prompt_matches = re.findall(prompt_content_pattern, answer_content, re.DOTALL)
                if prompt_matches:
                    # Check if all prompts are in the expected format
                    # Check if there are any other content in the answer tag
                    answer_content = answer_content.replace('[', '').replace(']', '').strip()
                    for prompt in prompt_matches:
                        answer_content = answer_content.replace(prompt, "").strip()
                    answer_content = answer_content.replace(" ", "").replace(',', '')
                    if answer_content:
                        # has prompt, but not in the expected format
                        reward = 0.2
                        rewards.append(reward)
                        # print(f"Answer content has unexpected format: {answer_content}")
                        continue
                    matched_cnt = 0
                    for prompt in prompt_matches:
                        prompt = prompt.strip()
                        prompt = prompt.lower().replace("_", "")
                        prompt = prompt.replace("\"", "")
                        # split by comma and strip each part
                        prompt_parts = [part.strip() for part in prompt.split(",")]
                        if len(prompt_parts) == 3:
                            size, position, name = prompt_parts
                            # check if size and position are in the expected format
                            # also check if name is in the all_classes_str
                            if (size in size_candidates and position in position_candidates and name in all_classes_str):
                                matched_cnt += 1
                    if matched_cnt > 0:
                        reward = matched_cnt / len(prompt_matches)  # reward is the ratio of matched prompts
                    else:
                        # has prompt, but not in the expected format
                        reward = 0.2
                else:
                    reward = 0.1 # no prompt content, but has answer tag

            rewards.append(reward)

        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, reward in zip(completion_contents, rewards):
                    f.write(f"Content: {content}\n")
                    f.write(f"Reward: {reward}\n")
                    f.write("----------------------------------\n")
        # print(f"Format reward for ROI proposal tool: {rewards}")
        return rewards
    
    @staticmethod
    def format_reward_rp_medsynth_omni(completions, **kwargs):
        """
        Check if the InternVL model output matches a specific format for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[ROI_NAME],…</answer>
        """
        import re
        import os
        from datetime import datetime
        general_format_pattern = r"<think>.*?</think>\s*<answer>(.*?)</answer>"
        prompt_content_pattern = r"\[(.*?)\]"
        completion_contents = [completion[0]["content"] for completion in completions]
        
        rewards = []
        for content in completion_contents:
            # first look for answer tag
            general_format_match = re.search(general_format_pattern, content, re.DOTALL)
            reward = 0.0
            if general_format_match:
                # then look for prompt content
                answer_content = general_format_match.group(1).strip()
                prompt_matches = re.findall(prompt_content_pattern, answer_content, re.DOTALL)
                if prompt_matches:
                    # Check if all prompts are in the expected format
                    # Check if there are any other content in the answer tag
                    answer_content = answer_content.replace('[', '').replace(']', '').strip()
                    for prompt in prompt_matches:
                        answer_content = answer_content.replace(prompt, "").strip()
                    answer_content = answer_content.replace(" ", "").replace(',', '').strip()
                    if answer_content:
                        # has prompt, but not in the expected format
                        reward = 0.2
                        rewards.append(reward)
                        # print(f"Answer content has unexpected format: {answer_content}")
                        continue
                    reward = 1.0
                else:
                    reward = 0.1 # no prompt content, but has answer tag

            rewards.append(reward)

        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, reward in zip(completion_contents, rewards):
                    f.write(f"Content: {content}\n")
                    f.write(f"Reward: {reward}\n")
                    f.write("----------------------------------\n")
        # print(f"Format reward for ROI proposal tool: {rewards}")
        return rewards
    
    @staticmethod
    def format_reward_rp_medsynth_omni_candidate(completions, **kwargs):
        """
        Check if the InternVL model output matches a specific format for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[ROI_NAME],…</answer>
        """
        import re
        import os
        from datetime import datetime
        general_format_pattern = r"<think>.*?</think>\s*<answer>(.*?)</answer>"
        prompt_content_pattern = r"\[(.*?)\]"
        completion_contents = [completion[0]["content"] for completion in completions]
        
        rewards = []
        for content in completion_contents:
            # first look for answer tag
            general_format_match = re.search(general_format_pattern, content, re.DOTALL)
            reward = 0.0
            if general_format_match:
                # then look for prompt content
                answer_content = general_format_match.group(1).strip()
                prompt_matches = re.findall(prompt_content_pattern, answer_content, re.DOTALL)
                if prompt_matches:
                    # Check if all prompts are in the expected format
                    # Check if there are any other content in the answer tag
                    answer_content = answer_content.replace('[', '').replace(']', '').strip()
                    for prompt in prompt_matches:
                        answer_content = answer_content.replace(prompt, "").strip()
                    answer_content = answer_content.replace(" ", "").replace(',', '')
                    if answer_content:
                        # has prompt, but not in the expected format
                        reward = 0.2
                        rewards.append(reward)
                        # print(f"Answer content has unexpected format: {answer_content}")
                        continue
                    matched_cnt = 0
                    for prompt in prompt_matches:
                        prompt = prompt.strip()
                        prompt = prompt.lower().replace("_", "")
                        prompt = prompt.replace("\"", "")
                        # split by comma and strip each part
                        roi_name = prompt.strip()
                        # check if size and position are in the expected format
                        # also check if name is in the all_classes_str
                        if roi_name in all_classes_str:
                            matched_cnt += 1
                    if matched_cnt > 0:
                        reward = matched_cnt / len(prompt_matches)  # reward is the ratio of matched prompts
                    else:
                        # has prompt, but not in the expected format
                        reward = 0.2
                else:
                    reward = 0.1 # no prompt content, but has answer tag

            rewards.append(reward)

        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, reward in zip(completion_contents, rewards):
                    f.write(f"Content: {content}\n")
                    f.write(f"Reward: {reward}\n")
                    f.write("----------------------------------\n")
        # print(f"Format reward for ROI proposal tool: {rewards}")
        return rewards
    
    @staticmethod
    def format_reward_visual_clue_selection(completions, **kwargs):
        """
        Check if the model output matches the expected format for visual clue selection.
        Expected format: <think>...</think><answer>[clue1, clue2, ...]</answer>
        """
        import re
        import os
        from datetime import datetime
        
        valid_clues = set(['zoom_in', 'mask', 'global'])
        general_format_pattern = r"<think>.*?</think>\s*<answer>(.*?)</answer>"
        clue_content_pattern = r"\[(.*?)\]"
        completion_contents = [completion[0]["content"] for completion in completions]
        
        rewards = []
        for content in completion_contents:
            general_format_match = re.search(general_format_pattern, content, re.DOTALL)
            reward = 0.0
            
            if general_format_match:
                answer_content = general_format_match.group(1).strip()
                clue_matches = re.findall(clue_content_pattern, answer_content, re.DOTALL)
                
                if clue_matches:
                    # Check if content outside brackets is minimal
                    if len(clue_matches) > 1:
                        reward = 0.2 # More than one clue bracket is not expected
                        rewards.append(reward)
                        continue
                    clean_content = answer_content
                    for clue_match in clue_matches:
                        clean_content = clean_content.replace(f"[{clue_match}]", "").strip()
                    clean_content = clean_content.replace(" ", "").replace(",", "")
                    
                    if clean_content:
                        reward = 0.2  # Partial credit for having clues but extra content
                        rewards.append(reward)
                        continue
                    
                    # Parse clues and validate
                    all_clues = []
                    for clue_match in clue_matches:
                        clues = [clue.strip().lower() for clue in clue_match.split(",")]
                        all_clues.extend(clues)
                    
                    valid_clue_count = sum(1 for clue in all_clues if clue in valid_clues)
                    if valid_clue_count > 0:
                        reward = valid_clue_count / len(all_clues)  # Ratio of valid clues
                    else:
                        reward = 0.2  # Has format but invalid clues
                else:
                    reward = 0.1  # Has answer tags but no clue content
            
            rewards.append(reward)
        
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, reward in zip(completion_contents, rewards):
                    f.write(f"Content: {content}\nReward: {reward}\n----------------------------------\n")
        
        return rewards
    
    @staticmethod
    def format_reward_visual_clue_selection_single(completions, **kwargs):
        """
        Check if the model output matches the expected format for visual clue selection.
        Expected format: <think>...</think><answer>[clue1]</answer>
        """
        import re
        import os
        from datetime import datetime
        
        valid_clues = set(['zoom_in', 'mask', 'global'])
        general_format_pattern = r"<think>.*?</think>\s*<answer>(.*?)</answer>"
        clue_content_pattern = r"\[(.*?)\]"
        completion_contents = [completion[0]["content"] for completion in completions]
        
        rewards = []
        for content in completion_contents:
            general_format_match = re.search(general_format_pattern, content, re.DOTALL)
            reward = 0.0
            
            if general_format_match:
                answer_content = general_format_match.group(1).strip()
                clue_matches = re.findall(clue_content_pattern, answer_content, re.DOTALL)
                
                if clue_matches:
                    # Check if content outside brackets is minimal
                    if len(clue_matches) > 1:
                        reward = 0.2 # More than one clue bracket is not expected
                        rewards.append(reward)
                        continue
                    clean_content = answer_content
                    for clue_match in clue_matches:
                        clean_content = clean_content.replace(f"[{clue_match}]", "").strip()
                    clean_content = clean_content.replace(" ", "").replace(",", "")
                    
                    if clean_content:
                        reward = 0.2  # Partial credit for having clues but extra content
                        rewards.append(reward)
                        continue
                    
                    # Parse clues and validate
                    all_clues = []
                    for clue_match in clue_matches:
                        clues = [clue.strip().lower() for clue in clue_match.split(",")]
                        all_clues.extend(clues)
                    
                    valid_clue_count = sum(1 for clue in all_clues if clue in valid_clues)
                    if valid_clue_count == 1:
                        reward = 1.0 / len(all_clues)  # Only one valid clue
                    elif valid_clue_count > 1:
                        reward = 1.0 / valid_clue_count  # More than one valid clue, partial credit
                    else:
                        reward = 0.2  # Has format but invalid clues
                else:
                    reward = 0.1  # Has answer tags but no clue content
            
            rewards.append(reward)
        
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
            with open(log_path.replace(".txt", "_format.txt"), "a", encoding='utf-8') as f:
                f.write(f"------------- {current_time} Format reward -------------\n")
                for content, reward in zip(completion_contents, rewards):
                    f.write(f"Content: {content}\nReward: {reward}\n----------------------------------\n")
        
        return rewards

    @staticmethod
    def accuracy_reward_roi_proposal_tool(completions, solution, **kwargs):
        """
        Calculate accuracy reward for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[SIZE, POSITION, NAME],…</answer>
        """
        import re
        import os
        import json
        from datetime import datetime
        
        size_prompt_list = [
            'very tiny size',
            'tiny size',
            'small size',
            'medium size',
            'large size',
            'very large size',
            'tiny',
            'small',
            'medium',
            'large',
            'very',
            'big',
            'huge',
            'size',
            'larger',
        ]
        location_prompt_list = [
            'upper',
            'lower',
            'left',
            'right',
            'center',
            'central',
            'middle',
            'top',
            'bottom',
            'side',
            'upper left',
            'upper right',
            'lower left',
            'lower right',
        ]
        aux_prompt_set = set(size_prompt_list + location_prompt_list)
        
        def remove_aux_prompts(prompt, aux_set):
            for aux in aux_set:
                prompt = prompt.replace(aux, '').replace(',', '').strip()
            return prompt
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        answer_pattern = r"<answer>(.*?)</answer>"
        action_pattern = r"<action>(.*?)</action>"
        prompt_content_pattern = r"\[(.*?)\]"
        
        for content, cur_solution in zip(contents, solution):
            action_list = [json.loads(action.strip()) for action in re.findall(action_pattern, cur_solution)]
            gt_prompt_str_list = [action['arguments']['prompt'] if 'arguments' in action and 'prompt' in action['arguments'] else '' for action in action_list]
            gt_prompt_str_list_simple = [remove_aux_prompts(prompt, aux_prompt_set) for prompt in gt_prompt_str_list]
            
            reward = 0.0
            try:
                ans_str = re.search(answer_pattern, content, re.DOTALL)
                if len(gt_prompt_str_list) == 0:
                    reward = 0.1
                elif ans_str:
                    # only consider the first answer
                    ans_str = ans_str.group(1).strip()
                    ans_str = ans_str.lower().replace("_", "")
                    ans_str = ans_str.replace(",", "")
                    ans_str = ans_str.replace("\"", "")
                    # extract the prompts from the answer
                    proposed_prompts = re.findall(prompt_content_pattern, ans_str, re.DOTALL)
                    if proposed_prompts:
                        proposed_prompts = [prompt.strip() for prompt in proposed_prompts]
                        # remove the auxiliary prompts
                        proposed_prompts_simple = [remove_aux_prompts(prompt, aux_prompt_set) for prompt in proposed_prompts]
                        # print(f"GT prompts: {gt_prompt_str_list}")
                        # print(f"Proposed prompts: {proposed_prompts}")
                        # print(f"GT prompts simple: {gt_prompt_str_list_simple}")
                        # print(f"Proposed prompts simple: {proposed_prompts_simple}")
                        # calculate the accuracy reward
                        exact_match = [1.0 if proposed_prompt in gt_prompt_str_list else 0.0 for proposed_prompt in proposed_prompts]
                        simple_match = [1.0 if proposed_prompt in gt_prompt_str_list_simple else 0.0 for proposed_prompt in proposed_prompts_simple]
                        
                        # calculate the final reward
                        exact_reward = sum(exact_match) / len(exact_match) if exact_match else 0.0
                        simple_reward = sum(simple_match) / len(simple_match) if simple_match else 0.0
                        reward = (exact_reward + simple_reward) / 2.0
                        # reward = max(exact_reward, simple_reward)  # use the maximum reward
                        if reward == 0.0:
                            # try to match each sub words
                            word_set_gt = set(word for prompt in gt_prompt_str_list_simple for word in prompt.split())
                            word_set_proposed = set(word for prompt in proposed_prompts_simple for word in prompt.split())
                            if word_set_gt & word_set_proposed:
                                reward = 0.2  # partial match
            except Exception as e:
                reward = 0.0
                pass
            rewards.append(reward)
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path")[0] if "image_path" in kwargs else None
                problem = kwargs.get("problem")[0]
                if reward <= 1.0:
                    with open(log_path, "a", encoding='utf-8') as f:
                        f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                        f.write(f"image_path: {image_path}\n")
                        f.write(f"problem: {problem}\n")
                        f.write(f"Content: {content}\n")
                        f.write(f"Solution: {cur_solution}\n")
        # print(f"Accuracy reward for ROI proposal tool: {rewards}")
        return rewards
    
    
    @staticmethod
    def accuracy_reward_rp_medsynth_omni(completions, solution, **kwargs):
        """
        Calculate accuracy reward for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[ROI_NAME],…</answer>
        """
        import re
        import os
        import json
        from datetime import datetime
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        answer_pattern = r"<answer>(.*?)</answer>"
        action_pattern = r"<action>(.*?)</action>"
        prompt_content_pattern = r"\[(.*?)\]"
        
        for content, cur_solution in zip(contents, solution):
            action_list = [json.loads(action.strip()) for action in re.findall(action_pattern, cur_solution)]
            gt_prompt_str_list = [action['arguments']['prompt'] if 'arguments' in action and 'prompt' in action['arguments'] else '' for action in action_list]
            
            reward = 0.0
            try:
                ans_str = re.search(answer_pattern, content, re.DOTALL)
                if len(gt_prompt_str_list) == 0:
                    reward = 0.1
                elif ans_str:
                    # only consider the first answer
                    ans_str = ans_str.group(1).strip()
                    ans_str = ans_str.lower().replace("_", "")
                    ans_str = ans_str.replace(",", "")
                    ans_str = ans_str.replace("\"", "")
                    # extract the prompts from the answer
                    proposed_prompts = re.findall(prompt_content_pattern, ans_str, re.DOTALL)
                    if proposed_prompts:
                        proposed_prompts = [prompt.strip() for prompt in proposed_prompts]
                        exact_match = [1.0 if proposed_prompt in gt_prompt_str_list else 0.0 for proposed_prompt in proposed_prompts]
                        
                        # calculate the final reward
                        exact_reward = sum(exact_match) / len(exact_match) if exact_match else 0.0
                        reward = exact_reward
                        # reward = max(exact_reward, simple_reward)  # use the maximum reward
            except Exception as e:
                reward = 0.0
                pass
            rewards.append(reward)
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path")[0] if "image_path" in kwargs else None
                problem = kwargs.get("problem")[0]
                if reward <= 1.0:
                    with open(log_path, "a", encoding='utf-8') as f:
                        f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                        f.write(f"image_path: {image_path}\n")
                        f.write(f"problem: {problem}\n")
                        f.write(f"Content: {content}\n")
                        f.write(f"Solution: {cur_solution}\n")
        # print(f"Accuracy reward for ROI proposal tool: {rewards}")
        return rewards

    @staticmethod
    def accuracy_reward_visual_clue_selection(completions, solution, **kwargs):
        """
        Calculate accuracy reward based on subset matching.
        Reward is 1.0 if predicted clues are a subset of ground truth clues.
        """
        import re
        import os
        from datetime import datetime
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        answer_pattern = r"<answer>(.*?)</answer>"
        clue_content_pattern = r"\[(.*?)\]"
        
        for content, gt_solution in zip(contents, solution):
            # Parse ground truth clues from solution format "zoom_in:mask:global"
            gt_solution = gt_solution.replace("<answer>", "").replace("</answer>", "").strip()
            gt_clues = set(gt_solution.strip().split(':'))
            
            reward = 0.0
            try:
                ans_match = re.search(answer_pattern, content, re.DOTALL)
                if ans_match:
                    answer_content = ans_match.group(1).strip()
                    clue_matches = re.findall(clue_content_pattern, answer_content, re.DOTALL)
                    
                    if clue_matches:
                        predicted_clues = set()
                        for clue_match in clue_matches:
                            clues = [clue.strip().lower() for clue in clue_match.split(",")]
                            predicted_clues.update(clues)
                        
                        # Check if predicted clues are a subset of ground truth
                        # print(f"GT clues: {gt_clues}, Predicted clues: {predicted_clues}")
                        if predicted_clues.issubset(gt_clues):
                            reward = 1.0 # any subset match is rewarded as 1.0
                        else:
                            # Calculate partial reward based on intersection
                            intersection = predicted_clues.intersection(gt_clues)
                            if intersection:
                                reward = len(intersection) / len(predicted_clues.union(gt_clues))
            except Exception:
                reward = 0.0
            
            rewards.append(reward)
            
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path", [""])[0]
                problem = kwargs.get("problem", [""])[0]
                with open(log_path.replace('.txt', '_accuracy.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                    f.write(f"image_path: {image_path}\nproblem: {problem}\n")
                    f.write(f"Content: {content}\nGT Solution: {gt_solution}\n")
        
        return rewards

    @staticmethod
    def accuracy_reward_visual_clue_selection_single(completions, solution, **kwargs):
        """
        Calculate accuracy reward based on subset matching.
        Reward is 1.0 if predicted clues are a subset of ground truth clues.
        """
        import re
        import os
        from datetime import datetime
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        answer_pattern = r"<answer>(.*?)</answer>"
        clue_content_pattern = r"\[(.*?)\]"
        
        for content, gt_solution in zip(contents, solution):
            # Parse ground truth clues from solution format "zoom_in:mask:global"
            gt_solution = gt_solution.replace("<answer>", "").replace("</answer>", "").strip()
            gt_clues = set(gt_solution.strip().split(':'))
            
            reward = 0.0
            try:
                ans_match = re.search(answer_pattern, content, re.DOTALL)
                if ans_match:
                    answer_content = ans_match.group(1).strip()
                    clue_matches = re.findall(clue_content_pattern, answer_content, re.DOTALL)
                    
                    if clue_matches:
                        predicted_clues = set()
                        for clue_match in clue_matches:
                            clues = [clue.strip().lower() for clue in clue_match.split(",")]
                            predicted_clues.update(clues)
                        
                        # Check if predicted clues are a subset of ground truth
                        # print(f"GT clues: {gt_clues}, Predicted clues: {predicted_clues}")
                        if len(predicted_clues) == 1 and predicted_clues.issubset(gt_clues):
                            reward = 1.0 # any subset match is rewarded as 1.0
                        elif len(predicted_clues) > 1 and predicted_clues.issubset(gt_clues):
                            reward = 1.0 / len(predicted_clues)  # more than one clue, partial credit
                        else:
                            # Calculate partial reward based on intersection
                            intersection = predicted_clues.intersection(gt_clues)
                            if intersection:
                                reward = len(intersection) / len(predicted_clues.union(gt_clues))
            except Exception:
                reward = 0.0
            
            rewards.append(reward)
            
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path", [""])[0]
                problem = kwargs.get("problem", [""])[0]
                with open(log_path.replace('.txt', '_accuracy.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                    f.write(f"image_path: {image_path}\nproblem: {problem}\n")
                    f.write(f"Content: {content}\nGT Solution: {gt_solution}\n")
        
        return rewards

    @staticmethod
    def accuracy_reward_visual_clue_selection_single_rand(completions, solution, **kwargs):
        """
        Calculate accuracy reward based on subset matching.
        Reward is 1.0 if predicted clues are a subset of ground truth clues.
        Randomly remove one clue from the ground truth to simulate single clue selection.
        """
        import re
        import os
        from datetime import datetime
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        answer_pattern = r"<answer>(.*?)</answer>"
        clue_content_pattern = r"\[(.*?)\]"
        
        for content, gt_solution in zip(contents, solution):
            # Parse ground truth clues from solution format "zoom_in:mask:global"
            gt_solution = gt_solution.replace("<answer>", "").replace("</answer>", "").strip()
            gt_clues = set(gt_solution.strip().split(':'))
            if len(gt_clues) > 1:
                import random
                gt_clues = set(random.sample(gt_clues, len(gt_clues)-1))  # randomly keep one clue
            
            reward = 0.0
            try:
                ans_match = re.search(answer_pattern, content, re.DOTALL)
                if ans_match:
                    answer_content = ans_match.group(1).strip()
                    clue_matches = re.findall(clue_content_pattern, answer_content, re.DOTALL)
                    
                    if clue_matches:
                        predicted_clues = set()
                        for clue_match in clue_matches:
                            clues = [clue.strip().lower() for clue in clue_match.split(",")]
                            predicted_clues.update(clues)
                        
                        # Check if predicted clues are a subset of ground truth
                        # print(f"GT clues: {gt_clues}, Predicted clues: {predicted_clues}")
                        if len(predicted_clues) == 1 and predicted_clues.issubset(gt_clues):
                            reward = 1.0 # any subset match is rewarded as 1.0
                        elif len(predicted_clues) > 1 and predicted_clues.issubset(gt_clues):
                            reward = 1.0 / len(predicted_clues)  # more than one clue, partial credit
                        else:
                            # Calculate partial reward based on intersection
                            intersection = predicted_clues.intersection(gt_clues)
                            if intersection:
                                reward = len(intersection) / len(predicted_clues.union(gt_clues))
            except Exception:
                reward = 0.0
            
            rewards.append(reward)
            
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path", [""])[0]
                problem = kwargs.get("problem", [""])[0]
                with open(log_path.replace('.txt', '_accuracy.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                    f.write(f"image_path: {image_path}\nproblem: {problem}\n")
                    f.write(f"Content: {content}\nGT Solution: {gt_solution}\n")
        
        return rewards

    @staticmethod
    def accuracy_reward_visual_clue_selection_complex(completions, solution, **kwargs):
        """
        Calculate accuracy reward with more nuanced scoring to avoid zero gradients.
        """
        import re
        import os
        from datetime import datetime
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        answer_pattern = r"<answer>(.*?)</answer>"
        clue_content_pattern = r"\[(.*?)\]"
        
        for content, gt_solution in zip(contents, solution):
            # Parse ground truth clues
            gt_solution = gt_solution.replace("<answer>", "").replace("</answer>", "").strip()
            gt_clues = set(gt_solution.strip().split(':'))
            
            reward = 0.0
            try:
                ans_match = re.search(answer_pattern, content, re.DOTALL)
                if ans_match:
                    answer_content = ans_match.group(1).strip()
                    clue_matches = re.findall(clue_content_pattern, answer_content, re.DOTALL)
                    
                    if clue_matches:
                        predicted_clues = set()
                        for clue_match in clue_matches:
                            clues = [clue.strip().lower() for clue in clue_match.split(",")]
                            predicted_clues.update(clues)
                        
                        # Calculate intersection and union
                        intersection = predicted_clues.intersection(gt_clues)
                        union = predicted_clues.union(gt_clues)
                        
                        if intersection:
                            # Jaccard similarity (intersection over union)
                            jaccard_score = len(intersection) / len(union)
                            
                            # Recall: how many GT clues were captured
                            recall = len(intersection) / len(gt_clues)
                            
                            # Precision: how many predicted clues were correct
                            precision = len(intersection) / len(predicted_clues) if predicted_clues else 0.0
                            
                            # F1 score
                            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                            
                            # Combined reward (you can adjust weights)
                            reward = 0.4 * jaccard_score + 0.3 * recall + 0.3 * f1_score
                            
                            # Bonus for getting all clues correct
                            if predicted_clues == gt_clues:
                                reward = min(1.0, reward + 0.2)
                        else:
                            # Small reward for valid format even if no correct clues
                            reward = 0.1
            except Exception:
                reward = 0.0
            
            rewards.append(reward)
            
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path", [""])[0]
                problem = kwargs.get("problem", [""])[0]
                with open(log_path.replace('.txt', '_accuracy.txt'), "a", encoding='utf-8') as f:
                    f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                    f.write(f"image_path: {image_path}\nproblem: {problem}\n")
                    f.write(f"Content: {content}\nGT Solution: {gt_solution}\n")
                    f.write(f"Predicted: {predicted_clues}, GT: {gt_clues}\n")
        
        return rewards

    @staticmethod
    def repetition_reward_roi_proposal_tool(completions, **kwargs):
        """
        Calculate repetition reward for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[SIZE, POSITION, NAME],…</answer>
        """
        import re
        import os
        from datetime import datetime
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        answer_pattern = r"<answer>(.*?)</answer>"
        
        for content in contents:
            reward = 0.0
            try:
                ans_str = re.search(answer_pattern, content, re.DOTALL)
                if ans_str:
                    ans_str = ans_str.group(1).strip()
                    ans_str = ans_str.lower().replace("_", "")
                    ans_str = ans_str.replace(",", "")
                    ans_str = ans_str.replace("\"", "")
                    # count the number of prompts in the answer
                    all_answers = re.findall(r"\[.*?\]", ans_str)
                    if all_answers:
                        proposal_set = set(all_answers)
                        rep_cnt = len(all_answers) - len(proposal_set)
                        if rep_cnt > 0:
                            reward = 1.0 / (rep_cnt + 1)
                        else:
                            reward = 1.0
                    else:
                        # if no answer found, set reward to 0.0 to avoid cheating
                        reward = 0.0
            except Exception as e:
                reward = 0.0
                pass
            rewards.append(reward)
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path")[0] if "image_path" in kwargs else None
                problem = kwargs.get("problem")[0]
                if reward <= 1.0:
                    with open(log_path.replace('.txt', '_repetition.txt'), "a", encoding='utf-8') as f:
                        f.write(f"------------- {current_time} Repetition reward: {reward} -------------\n")
                        f.write(f"image_path: {image_path}\n")
                        f.write(f"problem: {problem}\n")
                        f.write(f"Content: {content}\n")
        return rewards

    @staticmethod
    def repetition_reward_visual_clue_selection(completions, **kwargs):
        """
        Penalize repeated visual clues in the output.
        """
        import re
        import os
        from datetime import datetime
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        answer_pattern = r"<answer>(.*?)</answer>"
        clue_content_pattern = r"\[(.*?)\]"
        
        for content in contents:
            reward = 1.0  # Start with full reward
            try:
                ans_match = re.search(answer_pattern, content, re.DOTALL)
                if ans_match:
                    answer_content = ans_match.group(1).strip()
                    clue_matches = re.findall(clue_content_pattern, answer_content, re.DOTALL)
                    
                    if clue_matches:
                        all_clues = []
                        for clue_match in clue_matches:
                            clues = [clue.strip().lower() for clue in clue_match.split(",")]
                            all_clues.extend(clues)
                        
                        unique_clues = set(all_clues)
                        repetition_count = len(all_clues) - len(unique_clues)
                        
                        if repetition_count > 0:
                            reward = 1.0 / (repetition_count + 1)
            except Exception:
                reward = 0.0
            
            rewards.append(reward)
        
        return rewards

    @staticmethod
    def length_reward_roi_proposal_tool(completions, **kwargs):
        """
        Calculate length reward for ROI proposal tool.
        The expected format is:
            <think>...</think>
            <answer>[SIZE, POSITION, NAME],…</answer>
        """
        import re
        import os
        from datetime import datetime
        
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        answer_pattern = r"<answer>(.*?)</answer>"
        
        for content in contents:
            reward = 0.0
            try:
                ans_str = re.findall(answer_pattern, content, re.DOTALL)
                # also punish cases with more than 1 answers
                if len(ans_str) == 1:
                    ans_str = ans_str[0].strip()
                    ans_str = ans_str.lower().replace("_", "")
                    ans_str = ans_str.replace(",", "")
                    ans_str = ans_str.replace("\"", "")
                    # count the number of prompts in the answer
                    prompt_count = len(re.findall(r"\[.*?\]", ans_str))
                    if prompt_count == 0:
                        reward = 0.0
                    elif prompt_count <= 5:
                        reward = 1.0  # reward is 1.0 if prompt_count is less than or equal to 5
                    else:
                        reward = 0.0  # Equation 2 gives no count reward above five proposals.
            except Exception as e:
                reward = 0.0
                pass
            rewards.append(reward)
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path")[0] if "image_path" in kwargs else None
                problem = kwargs.get("problem")[0]
                if reward <= 1.0:
                    with open(log_path.replace('.txt', '_length.txt'), "a", encoding='utf-8') as f:
                        f.write(f"------------- {current_time} Length reward: {reward} -------------\n")
                        f.write(f"image_path: {image_path}\n")
                        f.write(f"problem: {problem}\n")
                        f.write(f"Content: {content}\n")
        return rewards

    @staticmethod
    def select_reward_func(func: str, task_type: str):
        if func == "accuracy":
            match task_type:
                case "rec":
                    return InternVLModule.iou_reward
                case "roi_proposal_bbox":
                    return InternVLModule.iou_reward_roi_proposal_bbox
                case "roi_proposal_tool":
                    return InternVLModule.accuracy_reward_roi_proposal_tool
                case "roi_proposal_tool_clean":
                    return InternVLModule.accuracy_reward_roi_proposal_tool
                case "roi_proposal_tool_candidate":
                    return InternVLModule.accuracy_reward_roi_proposal_tool
                case "rp_medsynth_omni":
                    return InternVLModule.accuracy_reward_rp_medsynth_omni
                case "rp_medsynth_omni_candidate":
                    return InternVLModule.accuracy_reward_rp_medsynth_omni
                case "visual_clue_selection":
                    return InternVLModule.accuracy_reward_visual_clue_selection
                case "visual_clue_selection_single":
                    return InternVLModule.accuracy_reward_visual_clue_selection_single
                case "visual_clue_selection_single_rand":
                    return InternVLModule.accuracy_reward_visual_clue_selection_single_rand
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "sentence_similarity_entity":
            match task_type:
                case "roi_proposal_tool" | "roi_proposal_tool_clean" | "roi_proposal_tool_candidate":
                    return sentenceSimilarityReward(segment_wise=False)
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "sentence_similarity":
            match task_type:
                case "roi_proposal_tool":
                    # return sentenceSimilarityReward()
                    # return sentenceSimilarityReward(segment_wise=True)
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="entity")
                case "roi_proposal_tool_clean":
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="entity", clean_mode=True)
                case "roi_proposal_tool_candidate":
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="entity", clean_mode=True)
                case "rp_medsynth_omni":
                    return sentenceSimilarityReward(segment_wise=False, clean_mode=True)
                case "rp_medsynth_omni_candidate":
                    return sentenceSimilarityReward(segment_wise=False, segment_weighted="entity", clean_mode=True)
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "sentence_similarity_full":
            match task_type:
                case "roi_proposal_tool":
                    return sentenceSimilarityReward(segment_wise=False, segment_weighted="mean")
                case "roi_proposal_tool_clean":
                    return sentenceSimilarityReward(segment_wise=False, segment_weighted="mean", clean_mode=True)
                case "roi_proposal_tool_candidate":
                    return sentenceSimilarityReward(segment_wise=False, segment_weighted="mean", clean_mode=True)
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "sentence_similarity_mean":
            match task_type:
                case "roi_proposal_tool":
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="mean")
                case "roi_proposal_tool_clean":
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="mean", clean_mode=True)
                case "roi_proposal_tool_candidate":
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="mean", clean_mode=True)
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "sentence_similarity_mc":
            match task_type:
                case "roi_proposal_tool":
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="mc")
                case "roi_proposal_tool_clean":
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="mc", clean_mode=True)
                case "roi_proposal_tool_candidate":
                    return sentenceSimilarityReward(segment_wise=True, segment_weighted="mc", clean_mode=True)
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "format":
            match task_type:
                case "rec":
                    return InternVLModule.format_reward_rec
                case "roi_proposal_bbox":
                    # return InternVLModule.format_reward_roi_proposal_bbox
                    return InternVLModule.format_reward_rec
                case "roi_proposal_tool":
                    return InternVLModule.format_reward_roi_proposal_tool
                case "roi_proposal_tool_clean":
                    return InternVLModule.format_reward_roi_proposal_tool_clean
                case "roi_proposal_tool_candidate":
                    return InternVLModule.format_reward_roi_proposal_tool_candidate
                case "rp_medsynth_omni":
                    return InternVLModule.format_reward_rp_medsynth_omni
                case "rp_medsynth_omni_candidate":
                    return InternVLModule.format_reward_rp_medsynth_omni_candidate
                case "visual_clue_selection":
                    return InternVLModule.format_reward_visual_clue_selection
                case "visual_clue_selection_single":
                    return InternVLModule.format_reward_visual_clue_selection_single
                case "visual_clue_selection_single_rand":
                    return InternVLModule.format_reward_visual_clue_selection_single
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "repetition":
            match task_type:
                case "roi_proposal_tool":
                    return InternVLModule.repetition_reward_roi_proposal_tool
                case "roi_proposal_tool_clean":
                    return InternVLModule.repetition_reward_roi_proposal_tool
                case "roi_proposal_tool_candidate":
                    return InternVLModule.repetition_reward_roi_proposal_tool
                case "rp_medsynth_omni":
                    return InternVLModule.repetition_reward_roi_proposal_tool
                case "rp_medsynth_omni_candidate":
                    return InternVLModule.repetition_reward_roi_proposal_tool
                case "visual_clue_selection":
                    return InternVLModule.repetition_reward_visual_clue_selection
                case "visual_clue_selection_single":
                    return InternVLModule.repetition_reward_visual_clue_selection
                case "visual_clue_selection_single_rand":
                    return InternVLModule.repetition_reward_visual_clue_selection
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        elif func == "length":
            match task_type:
                case "roi_proposal_tool":
                    return InternVLModule.length_reward_roi_proposal_tool
                case "roi_proposal_tool_clean":
                    return InternVLModule.length_reward_roi_proposal_tool
                case "roi_proposal_tool_candidate":
                    return InternVLModule.length_reward_roi_proposal_tool
                case "rp_medsynth_omni":
                    return InternVLModule.length_reward_roi_proposal_tool
                case "rp_medsynth_omni_candidate":
                    return InternVLModule.length_reward_roi_proposal_tool
                case _:
                    raise ValueError(f"Unsupported reward function: {func}")
        else:
            raise ValueError(f"Unsupported reward function: {func}")


def process_conversation_list(conversation_list, system_message=None, image_newline=True):
    if system_message is not None:
        conversation_list = conversation_list[1:]
    processed_list = []
    
    for item in conversation_list:
        role = item["role"]
        content = item["content"]
        
        if isinstance(content, list):
            overall_str = ""
            for content_item in content:
                if content_item.get("type") == "image":
                    overall_str += "<image>" if not image_newline else "<image>\n"
                elif content_item.get("type") == "text":
                    overall_str += content_item.get("text")
                else:
                    raise ValueError(f"Unsupported content type: {type(content_item)}")
            processed_list.append(overall_str)
        elif isinstance(content, str):
            processed_list.append(content)
        else:
            raise ValueError(f"Unsupported content type: {type(content)}")
    
    return processed_list

def extract_system_message(conversation_list):
    if conversation_list[0]["role"] == "system":
        if isinstance(conversation_list[0]["content"], list):
            return conversation_list[0]["content"][0]["text"]
        else:
            return conversation_list[0]["content"]
    return None


def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


class sentenceSimilarityReward(torch.nn.Module):
    
    def __init__(
        self,
        mode_name: str = "all-MiniLM-L6-v2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        segment_wise: bool = False,
        use_optimal_assignment: bool = True,
        segment_weighted: str = "mean",
        clean_mode: bool = False,
    ):
        super().__init__()
        self.model = SentenceTransformer(mode_name, device=device)
        self.model.eval()
        self.segment_wise = segment_wise
        self.use_optimal_assignment = use_optimal_assignment
        self.segment_weighted = segment_weighted
        self.clean_mode = clean_mode
        self.__name__ = "sentenceSimilarityReward"
        
        # rank candidates inversely by length
        # so that the longest candidates are matched first
        if self.clean_mode:
            self.size_candidates = sorted([
                "small size", "medium size", "large size"
            ], key=lambda x: -len(x))
        else:
            self.size_candidates = sorted([
                "tiny size", "very tiny size", "small size", "medium size", "large size", "very large size"
            ], key=lambda x: -len(x))
        self.position_candidates = sorted([
            "center", "upper left", "upper right", "lower left", "lower right", 
            "upper", "lower", "left", "right"
        ], key=lambda x: -len(x))

    
    def _compute_similarity(self, text1, text2):
        """
        Compute cosine similarity between two texts.
        """
        embeddings1 = self.model.encode(text1, 
                                        normalize_embeddings=True, 
                                        show_progress_bar=False)
        embeddings2 = self.model.encode(text2, 
                                        normalize_embeddings=True, 
                                        show_progress_bar=False)
        cosine_scores = embeddings1 @ embeddings2.T
        return cosine_scores.item()
    
    def _get_segments(self, text):
        size_segment = ''
        for size in self.size_candidates:
            if size in text:
                size_segment = size
                break
        position_segment = ''
        for position in self.position_candidates:
            if position in text:
                position_segment = position
                break
        
        return size_segment, position_segment
    
    def _compute_segment_wise_similarity(self, text1, text2, return_dict=False):
        """
        Compute segment-wise similarity between a text and a list of ground truth prompts.
        """
        size1, position1 = self._get_segments(text1)
        size2, position2 = self._get_segments(text2)
        size1 = size1.replace('size', '').strip()
        size2 = size2.replace('size', '').strip()
        size_similarity = self._compute_similarity(size1, size2)
        if not (set(position1.split()) & set(position2.split())):
            position_similarity = 0.0 # No overlap in position, return 0 similarity
        else:
            position_similarity = self._compute_similarity(position1, position2)
        size_hit = float(size1 == size2)
        position_hit = float(position1 == position2)
        
        entity1 = text1.replace(size1, '').replace(position1, '').strip()
        entity2 = text2.replace(size2, '').replace(position2, '').strip()
        if not entity1 or not entity2:
            overall_similarity = 0.0
        else:
            overall_similarity = self._compute_similarity(entity1, entity2)
        overall_similarity = min(overall_similarity, 1.0)  # Ensure similarity is in [0, 1]
        
        # print(f"Size1: {size1}, Size2: {size2}, Position1: {position1}, Position2: {position2}, Entity1: {entity1}, Entity2: {entity2}")
        # print(f"Size similarity: {size_similarity}, Position similarity: {position_similarity}, Overall similarity: {overall_similarity}")
        if self.segment_weighted == "mean":
            similarity = (size_similarity + position_similarity + overall_similarity) / 3.0
        elif self.segment_weighted == "entity":
            similarity = 0.15 * size_similarity + 0.15 * position_similarity + 0.7 * overall_similarity
        elif self.segment_weighted == "mc":
            similarity = (size_hit + position_hit + overall_similarity) / 3.0
        else:
            raise ValueError(f"Unsupported weighted method: {self.segment_weighted}. Use 'mean' or 'entity'.")
    
        if return_dict:
            return {
                "size_similarity": size_similarity,
                "position_similarity": position_similarity,
                "overall_similarity": overall_similarity,
                "similarity": similarity,
                "size_hit": size_hit,
                "position_hit": position_hit,
            }
        else:
            return similarity


    def optimal_assignment(self, proposed_prompts, gt_prompts, return_dict=False):
        if not proposed_prompts or not gt_prompts:
            return 0.0
        M, N = len(proposed_prompts), len(gt_prompts)
        if self.segment_wise:
            similarity_matrix = np.fromiter(
                (self._compute_segment_wise_similarity(p, g) for p in proposed_prompts for g in gt_prompts),
                dtype=np.float32,
                count=M * N
            ).reshape(M, N)
        else:
            similarity_matrix = np.fromiter(
                (self._compute_similarity(p, g) for p in proposed_prompts for g in gt_prompts),
                dtype=np.float32,
                count=M * N
            ).reshape(M, N)
        
        cost = - similarity_matrix  # We want to maximize similarity, so we minimize the negative similarity
        
        row_ind, col_ind = linear_sum_assignment(cost)
        total_similarity = similarity_matrix[row_ind, col_ind].sum()

        if os.getenv("REWARD_DEBUG_MODE") == "true":
            # print each match
            for i, j in zip(row_ind, col_ind):
                print(f"Proposed: {proposed_prompts[i]}, GT: {gt_prompts[j]}, Similarity: {similarity_matrix[i, j]}")
            print(f"Total similarity: {total_similarity}, M: {M}, N: {N}")

        # Normalize by the matched-set size, following the CARE paper
        # This can ensure the model tries to match as many prompts as possible
        # This will also discourage mis-matching when M > N
        if return_dict:
            return {
                "mean_similarity": total_similarity / min(M, N),
                "row_ind": row_ind,
                "col_ind": col_ind,
                "similarity_matrix": similarity_matrix,
            }
        else:
            return total_similarity / min(M, N)


    def forward(self, completions, solution, **kwargs):
        """
        Calculate the similarity between the content and the solution.
        The content is expected to be a list of strings, and the solution is a string.
        """
        import os
        import re
        import json
        from datetime import datetime
        
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        contents = [completion[0]["content"] for completion in completions]
        rewards = []
        answer_pattern = r"<answer>(.*?)</answer>"
        action_pattern = r"<action>(.*?)</action>"
        prompt_content_pattern = r"\[(.*?)\]"
        
        for content, cur_solution in zip(contents, solution):
            action_list = [json.loads(action.strip()) for action in re.findall(action_pattern, cur_solution)]
            gt_prompt_str_list = [action['arguments']['prompt'].replace(',', '') if 'arguments' in action and 'prompt' in action['arguments'] else '' for action in action_list]
            
            reward = 0.0
            try:
                ans_str = re.search(answer_pattern, content, re.DOTALL)
                if len(gt_prompt_str_list) == 0:
                    reward = 0.1
                elif ans_str:
                    # only consider the first answer
                    ans_str = ans_str.group(1).strip()
                    ans_str = ans_str.lower().replace("_", "")
                    ans_str = ans_str.replace(",", "")
                    ans_str = ans_str.replace("\"", "")
                    # extract the prompts from the answer
                    proposed_prompts = re.findall(prompt_content_pattern, ans_str, re.DOTALL)
                    if proposed_prompts:
                        proposed_prompts = [prompt.strip() for prompt in proposed_prompts]
                        # calculate the accuracy reward
                        if self.use_optimal_assignment:
                            # This solution uses MK algorithm to find the optimal assignment between proposed prompts and ground truth prompts.
                            # This will make the task harder since the reward is based on the overall context of the prompts.
                            # This also encourages both recall and precision of the response.
                            reward = self.optimal_assignment(proposed_prompts, gt_prompt_str_list)
                        else:
                            # Current solution maximizes the similarity between each proposed prompt and the ground truth prompts individually, and does consider many-to-one matching.
                            # This may be problematic since it does not consider the overall context of the prompts.
                            # Model can cheat by generating prompts that are similar to only one of the ground truth prompts.
                            # But ignoring the rest of the prompts. This is why the generation is full of tiny-sized prompts.
                            # This solution only encourage the precision of the response, but not recall.
                            if self.segment_wise:
                                reward = [max(self._compute_segment_wise_similarity(proposed_prompt, gt_prompt) for gt_prompt in gt_prompt_str_list) for proposed_prompt in proposed_prompts]
                            else:
                                reward = [max(self._compute_similarity(proposed_prompt, gt_prompt) for gt_prompt in gt_prompt_str_list) for proposed_prompt in proposed_prompts]
                            reward = sum(reward) / len(reward) if reward else 0.0
            except Exception as e:
                reward = 0.0
                pass
            rewards.append(reward)
            
            if os.getenv("DEBUG_MODE") == "true":
                log_path = os.getenv("LOG_PATH")
                current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
                image_path = kwargs.get("image_path")[0] if "image_path" in kwargs else None
                problem = kwargs.get("problem")[0]
                if reward <= 1.0:
                    with open(log_path.replace('.txt', '_sentSim.txt'), "a", encoding='utf-8') as f:
                        f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                        f.write(f"image_path: {image_path}\n")
                        f.write(f"problem: {problem}\n")
                        f.write(f"Content: {content}\n")
                        f.write(f"Solution: {gt_prompt_str_list}\n")
        return rewards

def forward_patch(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs: Any,
) -> Union[Tuple, CausalLMOutputWithPast]:
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    image_flags = image_flags.squeeze(-1)
    input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

    vit_embeds = self.extract_feature(pixel_values)
    vit_embeds = vit_embeds[image_flags == 1]
    vit_batch_size = pixel_values.shape[0]

    B, N, C = input_embeds.shape
    input_embeds = input_embeds.reshape(B * N, C)

    if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        print(f'dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}')

    input_ids = input_ids.reshape(B * N)
    selected = (input_ids == self.img_context_token_id)
    try:
        input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
    except Exception as e:
        vit_embeds = vit_embeds.reshape(-1, C)
        print(f'warning: {e}, input_embeds[selected].shape={input_embeds[selected].shape}, '
                f'vit_embeds.shape={vit_embeds.shape}')
        n_token = min(selected.sum(), vit_embeds.size(0))
        input_embeds[selected][:n_token] = input_embeds[selected][:n_token] * 0.0 + vit_embeds[:n_token]

    input_embeds = input_embeds.reshape(B, N, C)

    outputs = self.language_model(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
    )
    logits = outputs.logits

    loss = None
    if labels is not None:
        # Shift so that tokens < n predict n
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        # Flatten the tokens
        loss_fct = CrossEntropyLoss()
        shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
        shift_labels = shift_labels.view(-1)
        # Enable model parallelism
        shift_labels = shift_labels.to(shift_logits.device)
        loss = loss_fct(shift_logits, shift_labels)

    if not return_dict:
        output = (logits,) + outputs[1:]
        return (loss,) + output if loss is not None else output

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )