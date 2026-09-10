from segment_anything_med2d import sam_model_registry
import torch.nn as nn
import torch
import argparse
import os
from torch import optim
from torch.utils.data import DataLoader
from segment_anything_med2d.data_utils import (
    FocalDiceloss_IoULoss,
    get_logger,
    generate_point,
    setting_prompt_none,
)
from segment_anything_med2d.DataLoader import TrainingDataset, stack_dict_batched
from segment_anything_med2d.metrics import SegMetrics
import time
from tqdm import tqdm
import numpy as np
import datetime
from torch.nn import functional as F
from torch import amp
import random
from PIL import Image
from peft import LoraConfig, get_peft_model, PeftModel
from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
try:
    import wandb
except ImportError:
    wandb = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", type=str, default="work_dirs", help="work dir")
    parser.add_argument(
        "--run_name", type=str, default="sam-med2d", help="run model name"
    )
    parser.add_argument("--epochs", type=int, default=15, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="train batch size")
    parser.add_argument("--image_size", type=int, default=256, help="image_size")
    parser.add_argument("--mask_num", type=int, default=5, help="get mask number")
    parser.add_argument("--per_mask", action="store_true", help="use per mask")
    parser.add_argument(
        "--data_path", type=str, default="data_demo", help="train data path"
    )
    parser.add_argument("--metrics", nargs="+", default=["iou", "dice"], help="metrics")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument(
        "--weight_decay", type=float, default=1e-2, help="weight decay for optimizer"
    )
    parser.add_argument("--resume", type=str, default=None, help="load resume")
    parser.add_argument("--cur_epoch", type=int, default=0, help="current epoch")
    parser.add_argument(
        "--model_type", type=str, default="vit_b_args", help="sam model_type"
    )
    parser.add_argument(
        "--sam_checkpoint",
        type=str,
        default=None,
        help="sam checkpoint",
    )
    parser.add_argument("--iter_point", type=int, default=8, help="point iterations")
    parser.add_argument("--lr_scheduler", type=str, default=None, help="lr scheduler")
    parser.add_argument(
        "--point_list", type=list, default=[1, 3, 5, 9], help="point_list"
    )
    parser.add_argument("--multimask", type=bool, default=True, help="ouput multimask")
    parser.add_argument(
        "--encoder_adapter", type=bool, default=True, help="use adapter"
    )
    parser.add_argument("--use_amp", action="store_true", help="use amp")
    parser.add_argument(
        "--ft_text_prompt", action="store_true", help="finetune text prompt"
    )
    parser.add_argument(
        "--ft_text_prompt_mix", action="store_true", help="finetune text prompt with other prompts"
    )
    parser.add_argument(
        "--freeze_image_encoder", action="store_true", help="freeze image encoder"
    )
    parser.add_argument(
        "--freeze_text_encoder", action="store_true", help="freeze text encoder"
    )
    parser.add_argument(
        "--freeze_text_encoder_layers", type=int, default=0, help="freeze text encoder layers"
    )
    parser.add_argument(
        "--freeze_embeddings", action="store_true", help="freeze text embeddings"
    )
    parser.add_argument(
        "--ft_all_image_encoder", action="store_true", help="fine-tune all image encoder"
    )
    parser.add_argument(
        "--text_embed_dim", type=int, default=None, help="text embed dim"
    )
    parser.add_argument(
        "--lora_decoder", action="store_true", help="use lora for decoder"
    )
    parser.add_argument(
        "--lora_image_encoder", action="store_true", help="use lora for image encoder"
    )
    parser.add_argument(
        "--lora_rank", type=int, default=8, help="lora rank"
    )
    parser.add_argument(
        "--tune_text_encoder", action="store_true", help="tune text encoder"
    )
    parser.add_argument(
        "--skip_decoder_iter", action="store_true", help="skip decoder iter"
    )
    parser.add_argument("--use_large", action="store_true", help="use large model")
    parser.add_argument("--use_wandb", action="store_true", help="enable Weights & Biases logging")
    parser.add_argument(
        "--wandb_project", type=str, default="sam-med2d", help="wandb project name"
    )
    parser.add_argument(
        "--wandb_entity", type=str, default=None, help="wandb entity name"
    )
    parser.add_argument(
        "--detailed_text_prompt", action="store_true", help="use complex text prompt"
    )

    parser.add_argument(
        "--use_all_text_tokens", action="store_true", help="use all text tokens"
    )
    parser.add_argument(
        "--layer_wise_fusion", action="store_true", help="use layer-wise fusion"
    )
    parser.add_argument(
        "--modality_embedding", action="store_true", help="use modality embedding"
    )
    parser.add_argument(
        "--linear_text_prompt_proj",
        action="store_true",
        help="use linear text projection",
    )
    parser.add_argument(
        "--image_modality", type=str, nargs="+", default=None, help="image modality"
    )
    parser.add_argument(
        "--single_entity",
        action="store_true",
        help="use masks with only single entity",
    )
    parser.add_argument(
        "--pathology_data_dir",
        type=str,
        default=None,
        help="pathology data directory to add pathology data",
    )
    parser.add_argument(
        "--iou_loss_weight",
        default=1.0,
        type=float,
        help="weight for iou loss in the total loss",
    )
    parser.add_argument(
        "--extra_info_prob",
        default=1.0,
        type=float,
        help="probability of using extra info in the training prompt",
    )
    parser.add_argument(
        "--info_prob_drop",
        default=0.0,
        type=float,
        help="ratio of training samples that will drop the extra info",
    )
    parser.add_argument(
        "--merge_masks",
        action="store_true",
        help="merge masks for instance of the same entity",
    )
    parser.add_argument(
        "--use_old_size_pos",
        action="store_true",
        help="use old size position text",
    )
    args = parser.parse_args()
    if args.resume is not None:
        args.sam_checkpoint = None
    return args


def to_device(batch_input, device):
    device_input = {}
    for key, value in batch_input.items():
        if value is not None:
            if key == "image" or key == "label":
                device_input[key] = value.float().to(device)
            elif type(value) is list or type(value) is torch.Size:
                device_input[key] = value
            else:
                device_input[key] = value.to(device)
        else:
            device_input[key] = value
    return device_input


def prompt_and_decoder(
    args, batched_input, model, image_embeddings, decoder_iter=False
):
    if batched_input["point_coords"] is not None:
        points = (batched_input["point_coords"], batched_input["point_labels"])
    else:
        points = None

    if decoder_iter:
        with torch.no_grad():
            sparse_embeddings, dense_embeddings = model.prompt_encoder(
                points=points,
                boxes=batched_input.get("boxes", None),
                masks=batched_input.get("mask_inputs", None),
                text_embeds=batched_input.get("text_embedding", None),
            )

    else:
        sparse_embeddings, dense_embeddings = model.prompt_encoder(
            points=points,
            boxes=batched_input.get("boxes", None),
            masks=batched_input.get("mask_inputs", None),
            text_embeds=batched_input.get("text_embedding", None),
        )

    low_res_masks, iou_predictions = model.mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=args.multimask,
    )

    if args.multimask:
        max_values, max_indexs = torch.max(iou_predictions, dim=1)
        max_values = max_values.unsqueeze(1)
        iou_predictions = max_values
        low_res = []
        for i, idx in enumerate(max_indexs):
            low_res.append(low_res_masks[i : i + 1, idx])
        low_res_masks = torch.stack(low_res, 0)

    masks = F.interpolate(
        low_res_masks,
        (args.image_size, args.image_size),
        mode="bilinear",
        align_corners=False,
    )
    return masks, low_res_masks, iou_predictions


def train_one_epoch(
    args,
    model,
    optimizer,
    train_loader,
    epoch,
    criterion,
    scaler=None,
    lr_scheduler=None,
):
    train_loader = tqdm(train_loader)
    train_losses = []
    train_iter_metrics = [0] * len(args.metrics)
    for batch, batched_input in enumerate(train_loader):
        batched_input = stack_dict_batched(batched_input)
        batched_input = to_device(batched_input, args.device)

        if args.ft_text_prompt:
            batched_input["point_coords"] = None
            batched_input["boxes"] = None
            batched_input["mask_inputs"] = None
            flag = "text"
        elif args.ft_text_prompt_mix and random.random() > 0.5:
            batched_input["point_coords"] = None
            batched_input["boxes"] = None
            batched_input["mask_inputs"] = None
            flag = "text"
        elif random.random() > 0.5:
            batched_input["point_coords"] = None
            batched_input["text"] = None
            batched_input["text_embedding"] = None
            flag = "boxes"
        else:
            batched_input["boxes"] = None
            batched_input["text"] = None
            batched_input["text_embedding"] = None
            flag = "point"

        # set adapter to true again
        if args.encoder_adapter and not args.freeze_image_encoder:
            for n, value in model.image_encoder.named_parameters():
                if "Adapter" in n:
                    value.requires_grad = True
                else:
                    value.requires_grad = False
        if args.ft_all_image_encoder:
            for n, value in model.named_parameters():
                if "image_encoder" in n:
                    value.requires_grad = True

        labels = batched_input["label"]
        with amp.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=args.use_amp
        ):
            # get text embedding if tune_text_encoder is True
            if args.tune_text_encoder:
                text_input = batched_input.get("text", None)
                if text_input is not None:
                    text_embedding = model.tokenizer(
                        text_input,
                        return_tensors="pt",
                        padding="max_length",
                        max_length=144,
                        truncation=True,
                    ).to(args.device)
                    text_embedding = model.text_encoder(
                        **text_embedding
                    ).last_hidden_state
                    batched_input["text_embedding"] = text_embedding[:, 0, :]
                    if args.use_all_text_tokens:
                        batched_input["text_fuse_embedding"] = text_embedding[:, 1:, :]
                    else:
                        batched_input["text_fuse_embedding"] = text_embedding[:, 0:1, :]
                else:
                    batched_input["text_embedding"] = None
                    batched_input["text_fuse_embedding"] = None

            if args.layer_wise_fusion:
                assert batched_input.get("text_fuse_embedding", None) is not None
                if args.mask_num > 1:
                    # repeat image embeddings for multiple masks
                    B = batched_input["image"].shape[0]
                    image_embedding_repeat = []
                    for i in range(B):
                        image_embed = batched_input["image"][i]
                        # repeat image embeddings for multiple masks
                        image_embed = image_embed.repeat(args.mask_num, 1, 1, 1)
                        image_embedding_repeat.append(image_embed)
                    image_input = torch.cat(image_embedding_repeat, dim=0)
                else:
                    image_input = batched_input["image"]
                image_embeddings = model.image_encoder(
                    image_input,
                    batched_input.get("text_fuse_embedding", None),
                )
            else:
                image_embeddings = model.image_encoder(batched_input["image"])

            B, _, _, _ = image_embeddings.shape
            if B != len(batched_input['text']):
                image_embeddings_repeat = []
                for i in range(B):
                    image_embed = image_embeddings[i]
                    # repeat image embeddings for multiple masks
                    image_embed = image_embed.repeat(args.mask_num, 1, 1, 1)
                    image_embeddings_repeat.append(image_embed)
                image_embeddings = torch.cat(image_embeddings_repeat, dim=0)

            masks, low_res_masks, iou_predictions = prompt_and_decoder(
                args, batched_input, model, image_embeddings, decoder_iter=False
            )
            loss, iou_pred_loss = criterion(masks, labels, iou_predictions, return_iou_loss=True)
            iou_pred_loss = iou_pred_loss.detach()

        # Use scaler for gradient scaling and updates
        scaler.scale(loss).backward(retain_graph=False)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        seg_results = SegMetrics(masks, labels, args.metrics)

        if int(batch + 1) % 50 == 0:
            print(
                f"Epoch: {epoch+1}, Batch: {batch+1}, first {flag} prompt: {seg_results}"
            )
            # Log metrics to wandb
            if args.use_wandb:
                step = epoch * len(train_loader) + batch
                wandb_log_dict = {
                    "train/step_loss": loss.item(),
                    "train/step_iou_pred_loss": iou_pred_loss.item(),
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                    "train/step": step,
                    "train/epoch": epoch + 1,
                    "train/batch": batch + 1,
                }
                for i, metric_name in enumerate(args.metrics):
                    wandb_log_dict[f"train/step_{metric_name}"] = seg_results[i]
                wandb.log(wandb_log_dict, step=step)

        if not args.skip_decoder_iter:
            point_num = random.choice(args.point_list)
            batched_input = generate_point(
                masks, labels, low_res_masks, batched_input, point_num
            )
            batched_input = to_device(batched_input, args.device)

            image_embeddings = image_embeddings.detach().clone()
            # freeze image encoder parameters include adapter
            for n, value in model.named_parameters():
                if "image_encoder" in n:
                    value.requires_grad = False

            init_mask_num = np.random.randint(1, args.iter_point - 1)
            for iter in range(args.iter_point):
                if iter == init_mask_num or iter == args.iter_point - 1:
                    batched_input = setting_prompt_none(batched_input)

                with amp.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=args.use_amp
                ):
                    masks, low_res_masks, iou_predictions = prompt_and_decoder(
                        args,
                        batched_input,
                        model,
                        image_embeddings,
                        decoder_iter=True,
                    )
                    loss = criterion(masks, labels, iou_predictions)

                # Use scaler for gradient scaling and updates
                scaler.scale(loss).backward(retain_graph=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                if iter != args.iter_point - 1:
                    point_num = random.choice(args.point_list)
                    batched_input = generate_point(
                        masks, labels, low_res_masks, batched_input, point_num
                    )
                    batched_input = to_device(batched_input, args.device)

                if int(batch + 1) % 50 == 0:
                    iter_seg_results = SegMetrics(masks, labels, args.metrics)
                    if iter == init_mask_num or iter == args.iter_point - 1:
                        print(
                            f"Epoch: {epoch+1}, Batch: {batch+1}, mask prompt: {iter_seg_results}"
                        )
                        if args.use_wandb:
                            step = epoch * len(train_loader) + batch
                            prompt_type = "mask"
                    else:
                        print(
                            f"Epoch: {epoch+1}, Batch: {batch+1}, point {point_num} prompt: {iter_seg_results}"
                        )
                        if args.use_wandb:
                            step = epoch * len(train_loader) + batch
                            prompt_type = f"point_{point_num}"

                    # Log iteration metrics to wandb
                    if args.use_wandb and int(batch + 1) % 50 == 0:
                        wandb_log_dict = {
                            "train/iter_step_loss": loss.item(),
                            "train/iter_step": step,
                            "train/iter_epoch": epoch + 1,
                            "train/iter_batch": batch + 1,
                            "train/iter": iter,
                        }
                        for i, metric_name in enumerate(args.metrics):
                            wandb_log_dict[f"train/iter_step_{metric_name}"] = (
                                iter_seg_results[i]
                            )
                        wandb.log(wandb_log_dict, step=step)

        if lr_scheduler is not None:
            lr_scheduler.step()

        if int(batch + 1) % 200 == 0:
            # print(f"epoch:{epoch+1}, iteration:{batch+1}, loss:{loss.item()}")

            # save input image, predicted masks, and labels
            os.makedirs(
                os.path.join(f"{args.work_dir}/sam_outputs/", args.run_name),
                exist_ok=True,
            )
            cur_image = batched_input["image"][0].cpu().numpy().transpose(1, 2, 0)
            cur_mask = masks[0][0].detach().cpu().numpy()
            cur_label = batched_input["label"][0, 0].cpu().numpy()
            cur_text_prompt = batched_input.get("text", None)[0]
            cur_image = (
                (cur_image - cur_image.min())
                / (cur_image.max() - cur_image.min())
                * 255
            )
            cur_mask = (
                (cur_mask - cur_mask.min()) / (cur_mask.max() - cur_mask.min()) * 255
            )
            cur_label = (
                (cur_label - cur_label.min())
                / (cur_label.max() - cur_label.min())
                * 255
            )
            cur_image = cur_image.astype(np.uint8)
            cur_mask = cur_mask.astype(np.uint8)
            cur_label = cur_label.astype(np.uint8)
            cur_image = Image.fromarray(cur_image)
            cur_mask = Image.fromarray(cur_mask)
            cur_label = Image.fromarray(cur_label)
            # concat three images in a grid
            cur_image = np.array(cur_image.convert('RGB').resize((336, 336)))
            cur_mask = np.array(cur_mask.convert('RGB').resize((336, 336)))
            cur_label = np.array(cur_label.convert('RGB').resize((336, 336)))
            concat_image = np.concatenate(
                [cur_image, cur_mask, cur_label], axis=1
            )
            concat_image = Image.fromarray(concat_image)
            concat_image.save(
                os.path.join(
                    f"{args.work_dir}/sam_outputs/", args.run_name, f"current_prediction.png"
                )
            )

            # Log images to wandb
            if args.use_wandb:
                wandb.log(
                    {
                        "examples/prediction": wandb.Image(
                            concat_image, caption=cur_text_prompt
                        ),
                    }
                )

            save_path = os.path.join(
                f"{args.work_dir}/models", args.run_name, f"last_sam.pth"
            )
            save_dict = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
            }
            if args.use_amp:
                save_dict["scaler"] = scaler.state_dict()
            torch.save(save_dict, save_path)

        train_losses.append(loss.item())

        gpu_info = {}
        gpu_info["gpu_name"] = args.device

        train_batch_metrics = SegMetrics(masks, labels, args.metrics)
        train_iter_metrics = [
            train_iter_metrics[i] + train_batch_metrics[i]
            for i in range(len(args.metrics))
        ]
        average_metrics = {
            args.metrics[i]: "{:.4f}".format(train_iter_metrics[i] / (batch + 1))
            for i in range(len(train_iter_metrics))
        }
        train_loader.set_postfix(
            avg_tr_loss=sum(train_losses) / len(train_losses),
            step_tr_loss=loss.item(),
            avg_seg=average_metrics,
            step_seg=train_batch_metrics,
        )

    return train_losses, train_iter_metrics


def valid_one_epoch(args, model, val_loader, epoch, criterion, scaler=None):
    model.eval()
    val_loader = tqdm(val_loader)
    val_losses = []
    val_iter_metrics = [0] * len(args.metrics)

    with torch.no_grad():
        for batch, batched_input in enumerate(val_loader):
            batched_input = stack_dict_batched(batched_input)
            batched_input = to_device(batched_input, args.device)

            # Set prompt type for validation
            if args.ft_text_prompt:
                batched_input["point_coords"] = None
                batched_input["boxes"] = None
                batched_input["mask_inputs"] = None
                flag = "text"
            elif args.ft_text_prompt_mix and random.random() > 0.5:
                batched_input["point_coords"] = None
                batched_input["boxes"] = None
                batched_input["mask_inputs"] = None
                flag = "text"
            elif random.random() > 0.5:
                batched_input["point_coords"] = None
                batched_input["text"] = None
                batched_input["text_embedding"] = None
                flag = "boxes"
            else:
                batched_input["boxes"] = None
                batched_input["text"] = None
                batched_input["text_embedding"] = None
                flag = "point"

            # Get text embedding if needed
            if args.tune_text_encoder:
                text_input = batched_input.get("text", None)
                if text_input is not None:
                    text_embedding = model.tokenizer(
                        text_input,
                        return_tensors="pt",
                        padding="max_length",
                        max_length=144,
                        truncation=True,
                    ).to(args.device)
                    text_embedding = model.text_encoder(
                        **text_embedding
                    ).last_hidden_state
                    batched_input["text_embedding"] = text_embedding[:, 0, :]
                    if args.use_all_text_tokens:
                        batched_input["text_fuse_embedding"] = text_embedding[:, 1:, :]
                    else:
                        batched_input["text_fuse_embedding"] = text_embedding[:, 0:1, :]
                else:
                    batched_input["text_embedding"] = None
                    batched_input["text_fuse_embedding"] = None

            # Process with amp if enabled
            labels = batched_input["label"]
            with amp.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=args.use_amp
            ):
                if args.layer_wise_fusion:
                    assert batched_input.get("text_fuse_embedding", None) is not None
                    if args.mask_num > 1:
                        # repeat image embeddings for multiple masks
                        B = batched_input["image"].shape[0]
                        image_embedding_repeat = []
                        for i in range(B):
                            image_embed = batched_input["image"][i]
                            # repeat image embeddings for multiple masks
                            image_embed = image_embed.repeat(args.mask_num, 1, 1, 1)
                            image_embedding_repeat.append(image_embed)
                        image_embeddings = torch.cat(image_embeddings_repeat, dim=0)
                    else:
                        image_input = batched_input["image"]
                    image_embeddings = model.image_encoder(
                        image_input,
                        batched_input.get("text_fuse_embedding", None),
                    )
                else:
                    image_embeddings = model.image_encoder(batched_input["image"])

                # Repeat image embeddings for multiple masks
                B, _, _, _ = image_embeddings.shape
                if B != len(batched_input['text']):
                    image_embeddings_repeat = []
                    for i in range(B):
                        image_embed = image_embeddings[i]
                        # repeat image embeddings for multiple masks
                        image_embed = image_embed.repeat(args.mask_num, 1, 1, 1)
                        image_embeddings_repeat.append(image_embed)
                    image_embeddings = torch.cat(image_embeddings_repeat, dim=0)

                masks, low_res_masks, iou_predictions = prompt_and_decoder(
                    args, batched_input, model, image_embeddings, decoder_iter=False
                )
                loss = criterion(masks, labels, iou_predictions)

            val_losses.append(loss.item())

            # Calculate and log metrics
            val_batch_metrics = SegMetrics(masks, labels, args.metrics)
            val_iter_metrics = [
                val_iter_metrics[i] + val_batch_metrics[i]
                for i in range(len(args.metrics))
            ]
            average_metrics = {
                args.metrics[i]: "{:.4f}".format(val_iter_metrics[i] / (batch + 1))
                for i in range(len(val_iter_metrics))
            }
            val_loader.set_postfix(
                avg_val_loss=sum(val_losses) / len(val_losses),
                step_val_loss=loss.item(),
                avg_seg=average_metrics,
                step_seg=val_batch_metrics,
            )

            # Log validation results periodically
            if int(batch + 1) % 50 == 0:
                print(
                    f"Validation Epoch: {epoch+1}, Batch: {batch+1}, {flag} prompt: {val_batch_metrics}"
                )

                # Log to wandb
                if args.use_wandb:
                    step = epoch * len(val_loader) + batch
                    wandb_log_dict = {
                        "val/step_loss": loss.item(),
                        "val/step": step,
                        "val/epoch": epoch + 1,
                        "val/batch": batch + 1,
                    }
                    for i, metric_name in enumerate(args.metrics):
                        wandb_log_dict[f"val/step_{metric_name}"] = val_batch_metrics[i]
                    wandb.log(wandb_log_dict, step=step)
                
                cur_image = batched_input["image"][0].cpu().numpy().transpose(1, 2, 0)
                cur_mask = masks[0][0].detach().cpu().numpy()
                cur_label = batched_input["label"][0, 0].cpu().numpy()
                cur_text_prompt = batched_input.get("text", None)[0]
                cur_image = (
                    (cur_image - cur_image.min())
                    / (cur_image.max() - cur_image.min())
                    * 255
                )
                cur_mask = (
                    (cur_mask - cur_mask.min()) / (cur_mask.max() - cur_mask.min()) * 255
                )
                cur_label = (
                    (cur_label - cur_label.min())
                    / (cur_label.max() - cur_label.min())
                    * 255
                )
                cur_image = cur_image.astype(np.uint8)
                cur_mask = cur_mask.astype(np.uint8)
                cur_label = cur_label.astype(np.uint8)
                cur_image = Image.fromarray(cur_image)
                cur_mask = Image.fromarray(cur_mask)
                cur_label = Image.fromarray(cur_label)
                # concat three images in a grid
                cur_image = np.array(cur_image.convert('RGB').resize((336, 336)))
                cur_mask = np.array(cur_mask.convert('RGB').resize((336, 336)))
                cur_label = np.array(cur_label.convert('RGB').resize((336, 336)))
                concat_image = np.concatenate(
                    [cur_image, cur_mask, cur_label], axis=1
                )
                concat_image = Image.fromarray(concat_image)
                concat_image.save(
                    os.path.join(
                        f"{args.work_dir}/sam_outputs/", args.run_name, f"current_prediction.png"
                    )
                )
                # Log images to wandb
                if args.use_wandb:
                    wandb.log(
                        {
                            "val_examples/prediction": wandb.Image(
                                concat_image, caption=cur_text_prompt
                            ),
                        }
                    )

    return val_losses, val_iter_metrics


def main(args):
    # Initialize wandb if enabled
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.run_name = f"{current_time}_{args.run_name}"

    train_dataset = TrainingDataset(
        args.data_path,
        image_size=args.image_size,
        mode="train",
        point_num=1,
        mask_num=args.mask_num,
        requires_name=False,
        use_large=args.use_large,
        detailed_text_prompt=args.detailed_text_prompt,
        per_mask=args.per_mask,
        modality=args.image_modality,
        single_entity=args.single_entity,
        merge_masks=args.merge_masks,
        use_old_size_pos=args.use_old_size_pos,
        pathology_data_dir=args.pathology_data_dir,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    print("*******Train data:", len(train_dataset))

    # Create validation dataloader if validation data path is provided
    val_loader = None
    val_dataset = TrainingDataset(
        args.data_path,
        image_size=args.image_size,
        mode="test",
        point_num=1,
        mask_num=args.mask_num,
        requires_name=False,
        use_large=args.use_large,
        detailed_text_prompt=args.detailed_text_prompt,
        per_mask=args.per_mask,
        modality=args.image_modality,
        single_entity=args.single_entity,
        merge_masks=args.merge_masks,
        use_old_size_pos=args.use_old_size_pos,
        pathology_data_dir=args.pathology_data_dir,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )
    print("*******Validation data:", len(val_dataset))

    model = sam_model_registry[args.model_type](args).to(args.device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = FocalDiceloss_IoULoss(iou_scale=args.iou_loss_weight)

    # Initialize scaler for AMP
    scaler = amp.GradScaler(enabled=args.use_amp)

    if args.lr_scheduler == "cosine":
        lr_scheduler = CosineAnnealingWarmupRestarts(
            optimizer,
            first_cycle_steps=args.epochs * len(train_loader),
            cycle_mult=1.0,
            max_lr=args.lr,
            min_lr=1e-6,
            warmup_steps=int(0.15 * args.epochs * len(train_loader)),
        )

    if args.resume is not None:
        with open(args.resume, "rb") as f:
            checkpoint = torch.load(f, weights_only=True)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            if args.use_amp and "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
            if args.lr_scheduler is not None:
                lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            print(f"*******load {args.resume}")
    if args.sam_checkpoint is not None:
        with open(args.sam_checkpoint, "rb") as f:
            checkpoint = torch.load(f, weights_only=True)
            missing, unexpected = model.load_state_dict(
                checkpoint["model"], strict=False
            )
            print(f"*******load {args.sam_checkpoint}")
            # if missing:
            #     print(f"*******Missing keys: {missing}")
            # if unexpected:
            #     print(f"*******Unexpected keys: {unexpected}")

    if args.use_amp:
        print("*******Mixed precision with PyTorch AMP")
    else:
        print("*******Do not use mixed precision")

    print(model)
    if args.encoder_adapter:
        print("*******Use adapter for image encoder")
        for n, value in model.image_encoder.named_parameters():
            if "Adapter" in n:
                value.requires_grad = True
            else:
                value.requires_grad = False
    if args.freeze_image_encoder:
        print("*******Freeze all image encoder")
        for n, value in model.image_encoder.named_parameters():
            value.requires_grad = False
    if args.ft_all_image_encoder or args.lora_image_encoder:
        print("*******Fine-tune all image encoder")
        for n, value in model.image_encoder.named_parameters():
            value.requires_grad = True
    if args.lora_decoder:
        for n, value in model.mask_decoder.named_parameters():
            value.requires_grad = False
    if args.tune_text_encoder:
        print("*******Tune text encoder")
        for n, value in model.text_encoder.named_parameters():
            if args.freeze_text_encoder:
                value.requires_grad = False
            elif "embedding" in n:
                if args.freeze_embeddings:
                    value.requires_grad = False
                else:
                    value.requires_grad = True
            elif args.freeze_text_encoder_layers > 0:
                if 'encoder.layer' in n:
                    layer_num = int(n.split('.')[2])
                    if layer_num < args.freeze_text_encoder_layers:
                        # print(f"*******Freeze text encoder layer {layer_num}")
                        value.requires_grad = False
                    else:
                        # print(f"*******Trainable text encoder layer {layer_num}")
                        value.requires_grad = True
            else:
                value.requires_grad = True

    if args.lora_decoder:
        print("*******Use Lora for mask decoder")
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=2*args.lora_rank,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        model.mask_decoder = get_peft_model(model.mask_decoder, lora_config)
        model.mask_decoder.print_trainable_parameters()
    if args.lora_image_encoder:
        print("*******Use Lora for image encoder")
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=2*args.lora_rank,
            lora_dropout=0.05,
            target_modules=["qkv"],
            bias="none",
        )
        model.image_encoder = get_peft_model(model.image_encoder, lora_config)
        model.image_encoder.print_trainable_parameters()
        

    total_trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f"*******Total trainable parameters: {total_trainable_params}")

    loggers = get_logger(
        os.path.join(
            args.work_dir,
            "sam_logs",
            f"{args.run_name}_{datetime.datetime.now().strftime('%Y%m%d-%H%M.log')}",
        )
    )

    best_val_loss = 1e10 if val_loader else None
    best_train_loss = 1e10
    l_train = len(train_loader)
    l_val = len(val_loader) if val_loader else 0
    
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            dir=args.work_dir,
            entity=args.wandb_entity,
            name=args.run_name,
            config=vars(args),
        )
        # Log model architecture
        wandb.run.notes = f"Model type: {args.model_type}, Data path: {args.data_path}"

    for epoch in range(args.cur_epoch, args.epochs):
        # Training phase
        model.train()
        train_metrics = {}
        start_time = time.time()
        os.makedirs(
            os.path.join(f"{args.work_dir}/models", args.run_name), exist_ok=True
        )
        
        if epoch >= args.info_prob_drop * args.epochs:
            print(f"*******Set extra info prob to {args.extra_info_prob} at epoch {epoch}")
            train_loader.dataset.info_prob = args.extra_info_prob
            if val_loader:
                val_loader.dataset.info_prob = args.extra_info_prob
        
        train_losses, train_iter_metrics = train_one_epoch(
            args, model, optimizer, train_loader, epoch, criterion, scaler, lr_scheduler
        )

        train_iter_metrics = [metric / l_train for metric in train_iter_metrics]
        train_metrics = {
            args.metrics[i]: "{:.4f}".format(train_iter_metrics[i])
            for i in range(len(train_iter_metrics))
        }

        average_train_loss = np.mean(train_losses)
        loggers.info(
            f"epoch: {epoch + 1}, lr: {lr_scheduler.get_lr()[0] if lr_scheduler is not None else args.lr}, Train loss: {average_train_loss:.4f}, metrics: {train_metrics}"
        )

        # Log epoch summary to wandb
        if args.use_wandb:
            wandb_dict = {
                "epoch": epoch + 1,
                "train/epoch_loss": average_train_loss,
                "learning_rate": (
                    lr_scheduler.get_lr()[0] if lr_scheduler is not None else args.lr
                ),
            }
            for i, metric_name in enumerate(args.metrics):
                wandb_dict[f"train/epoch_{metric_name}"] = train_iter_metrics[i]
            wandb.log(wandb_dict)

        # Validation phase
        if val_loader:
            model.eval()
            val_metrics = {}
            val_losses, val_iter_metrics = valid_one_epoch(
                args, model, val_loader, epoch, criterion, scaler
            )

            val_iter_metrics = [metric / l_val for metric in val_iter_metrics]
            val_metrics = {
                args.metrics[i]: "{:.4f}".format(val_iter_metrics[i])
                for i in range(len(val_iter_metrics))
            }

            average_val_loss = np.mean(val_losses)
            loggers.info(
                f"epoch: {epoch + 1}, Validation loss: {average_val_loss:.4f}, metrics: {val_metrics}"
            )

            # Log validation summary to wandb
            if args.use_wandb:
                wandb_dict = {
                    "epoch": epoch + 1,
                    "val/epoch_loss": average_val_loss,
                }
                for i, metric_name in enumerate(args.metrics):
                    wandb_dict[f"val/epoch_{metric_name}"] = val_iter_metrics[i]
                wandb.log(wandb_dict)

            # Save model if validation loss improved
            if average_val_loss < best_val_loss:
                best_val_loss = average_val_loss
                save_path = os.path.join(
                    args.work_dir, "models", args.run_name, f"current_best_val_sam.pth"
                )
                save_dict = {
                    "model": model.float().state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                }
                if args.use_amp:
                    save_dict["scaler"] = scaler.state_dict()
                torch.save(save_dict, save_path)
                loggers.info(f"New best validation model saved at epoch {epoch+1}")

                # Log best model metrics to wandb
                if args.use_wandb:
                    wandb.run.summary["best_val_loss"] = best_val_loss
                    for i, metric_name in enumerate(args.metrics):
                        wandb.run.summary[f"best_val_{metric_name}"] = val_iter_metrics[
                            i
                        ]

        # Always save model if train loss improved (for backwards compatibility)
        if average_train_loss < best_train_loss:
            best_train_loss = average_train_loss
            save_path = os.path.join(
                args.work_dir, "models", args.run_name, f"last_sam.pth"
            )
            save_dict = {
                "model": model.float().state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
            }
            if args.use_amp:
                save_dict["scaler"] = scaler.state_dict()
            torch.save(save_dict, save_path)

            # Log best training metrics to wandb
            if args.use_wandb:
                wandb.run.summary["best_train_loss"] = best_train_loss
                for i, metric_name in enumerate(args.metrics):
                    wandb.run.summary[f"best_train_{metric_name}"] = train_iter_metrics[
                        i
                    ]

        end_time = time.time()
        print(f"Epoch {epoch+1} time: {end_time - start_time:.2f}s")

    # Close wandb run
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    args = parse_args()
    main(args)
