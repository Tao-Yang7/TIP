import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import open_clip
import wandb
from core import my_test_nega_clip, training_main_loop
from models.models import NegaPromptCLIP

os.environ["WANDB_MODE"] = "disabled"

parser = argparse.ArgumentParser("Anonymized Training Script")
parser.add_argument('--dataset', type=str, default='cifar100')
parser.add_argument('--dataroot', type=str, default='./data')
parser.add_argument('--closeset-ratio', type=float, default=0.2)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--lr', type=float, default=0.01)
parser.add_argument('--max-epoch', type=int, default=100)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--clip_backbone', type=str, default='ViT-B/16')
parser.add_argument('--NEGA_CTX', type=int, default=2)


def main_worker(options):
    os.environ['CUDA_VISIBLE_DEVICES'] = options['gpu']
    torch.manual_seed(options['seed'])
    cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if options['dataset'] == "cifar80N":
        from data.cifar100 import build_dataset_loader, class_names
        _, trainloader, testloader = build_dataset_loader(
            closeset_ratio=options['closeset_ratio'],
            batch_size=options['batch_size']
        )
        classnames = class_names[:80]
    elif options['dataset'] == "stanford_cars":
        from data.stanford.my_stanford_cars import get_stanford_cars, get_stanford_cars_classnames
        trainloader, testloader = get_stanford_cars(
            batch_size=options['batch_size'],
            num_shots=16
        )
        classnames = get_stanford_cars_classnames()
    else:
        from data.webfg import build_webfg_dataloader, get_webfg_class_names
        _, trainloader, testloader = build_webfg_dataloader(
            options['dataset'],
            batch_size=options['batch_size']
        )
        classnames = get_webfg_class_names(options['dataset'])

    options['num_classes'] = len(classnames)
    options['classnames'] = [name.replace('_', ' ') for name in classnames]
    options['CTX_INIT'] = "a photo of a"
    options['N_CTX'] = 4

    clip_model, _, _ = open_clip.create_model_and_transforms(
        'ViT-B-16',
        pretrained='openai'
    )
    clip_model.dtype = torch.float32
    clip_model = clip_model.to(device)

    for params in clip_model.parameters():
        params.requires_grad_(False)

    model = NegaPromptCLIP(options, classnames, clip_model)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    my_test_nega_clip(model, testloader)

    # training_main_loop(model, trainloader, testloader, None, options)


if __name__ == '__main__':
    args = parser.parse_args()
    main_worker(vars(args))
    sys.exit(0)