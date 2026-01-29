import os
import argparse
import logging
import numpy as np
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from datetime import datetime

from models.models import NegaPromptCLIP
from core import my_test_nega_clip, my_test_noOOD
from open_clip import create_model_and_transforms

from new.joint_training_utils import (
    unified_sample_selection,
    train_joint_all
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Stage2 training script")

    parser.add_argument("--dataset", type=str, default="cifar100")
    parser.add_argument("--clip_backbone", type=str, default="ViT-B/16")
    parser.add_argument("--max_epoch", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument('--delora', action='store_true')
    parser.add_argument('--partial', type=int, default=1)
    parser.add_argument('--rank', type=int, default=2)

    parser.add_argument("--closeset-ratio", type=float, default=0.8)
    parser.add_argument("--id_noise_ratio", type=float, default=0.2)
    parser.add_argument("--ood_ratio", type=float, default=0.2)
    parser.add_argument("--noise_type", type=str, default='symmetric')
    parser.add_argument("--NEGA_CTX", type=int, default=2)
    parser.add_argument("--pretrained-model", type=str, default=None)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.dataset == "cifar80N":
        from data.cifar100 import build_dataset_loader, class_names
        _, trainloader, testloader = build_dataset_loader(
            closeset_ratio=args.closeset_ratio,
            batch_size=args.batch_size,
            noise_type=args.noise_type
        )
        classnames = class_names[:80]
    elif args.dataset == "stanford_cars":
        from data.stanford.my_stanford_cars import get_stanford_cars, get_stanford_cars_classnames
        trainloader, testloader = get_stanford_cars(
            batch_size=args.batch_size,
            num_shots=16,
            noise_type='symmetric',
            noise_rate=args.closeset_ratio,
            seed=args.seed
        )
        classnames = get_stanford_cars_classnames()
    else:
        from data.webfg import build_webfg_dataloader, get_webfg_class_names
        _, trainloader, testloader = build_webfg_dataloader(args.dataset, batch_size=args.batch_size)
        classnames = get_webfg_class_names(args.dataset)

    clip_model, _, _ = create_model_and_transforms('ViT-B-16', pretrained='openai')

    cfg = {
        'NEGA_CTX': args.NEGA_CTX,
        'stage': 2,
        'delora': args.delora,
        'N_CTX': 16,
        'CTX_INIT': 'a photo of a "{}"',
        'CSC': 0,
        'batch_size': args.batch_size,
        'rank': args.rank,
        'partial': args.partial,
        'id_num': 30,
        'clean_num': 30,
        'ood_num': 1200,
    }

    clip_model.dtype = torch.float32
    clip_model.visual.input_resolution = 224
    clip_model.to(device)

    for params in clip_model.parameters():
        params.requires_grad_(False)

    model = NegaPromptCLIP(cfg, classnames, clip_model).to(device)

    if args.pretrained_model and os.path.exists(args.pretrained_model):
        checkpoint = torch.load(args.pretrained_model, map_location=device)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=False)

    lora_params = [p for name, p in model.named_parameters() if
                   'lora' in name or "A_clean" in name or "B_clean" in name]
    positive_params = [p for name, p in model.named_parameters() if "prompt_learner.ctx_positive" in name]
    negative_params = [p for name, p in model.named_parameters() if "prompt_learner.ctx_negative" in name]

    joint_optimizer = torch.optim.SGD([
        {'params': lora_params, 'lr': 5e-4},
        {'params': positive_params, 'lr': 1e-3},
        {'params': negative_params, 'lr': 1e-3}
    ], momentum=0.9)

    joint_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(joint_optimizer, T_max=args.max_epoch, eta_min=2e-5)

    model_states = {-1: copy.deepcopy(model.state_dict())}
    best_acc = -1

    single_split_dict = unified_sample_selection(model, trainloader, cfg, epoch=-1)

    run = wandb.init(project="stage2_training", name=f"{args.dataset}_joint", config=vars(args))
    save_path = f"./checkpoints/{args.dataset}_best_s2.pth"
    os.makedirs("./checkpoints", exist_ok=True)

    for epoch in range(args.max_epoch):
        logger.info(f"Epoch {epoch}/{args.max_epoch} - Joint Training")

        avg_loss, _ = train_joint_all(
            model=model,
            optimizer=joint_optimizer,
            scheduler=joint_scheduler,
            trainloader=trainloader,
            run=run,
            cfg=cfg,
            epoch=epoch,
            sample_indices=single_split_dict,
            model_states=model_states,
            classnames=classnames
        )

        results = my_test_noOOD(model, testloader)
        current_acc = results['ID']['acc']
        run.log({"acc": current_acc, "loss": avg_loss})

        if current_acc > best_acc:
            best_acc = current_acc
            torch.save(model.state_dict(), save_path)
            logger.info(f"New best accuracy: {best_acc:.4f} saved to {save_path}")

        if (epoch + 1) % 5 == 0:
            single_split_dict = unified_sample_selection(model, trainloader, cfg, epoch=epoch)

    logger.info(f"Training finished. Best Accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()