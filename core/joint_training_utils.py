import os
import itertools
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from open_clip import create_model_and_transforms


class JointTrainingDataset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample_idx = self.indices[idx]
        sample = self.dataset[sample_idx]
        return {
            'data': sample['data'],
            'label': sample['label']
        }


def get_before_model(cfg, classnames):
    from models.models import NegaPromptCLIP
    clip_model, _, preprocess = create_model_and_transforms(
        'ViT-B-16',
        pretrained=cfg.get('PRETRAINED_PATH')
    )
    clip_model.dtype = torch.float32
    clip_model.visual.input_resolution = 224
    clip_model.to('cuda')
    before_model = NegaPromptCLIP(cfg, classnames, clip_model).to('cuda')
    return before_model


def unified_sample_selection(model, trainloader, cfg, epoch=None):
    n_nega_ctx = cfg.get('NEGA_CTX', 2)
    model.eval()

    all_score1 = []
    all_score2 = []
    all_labels = []
    all_original_indices = []

    with torch.no_grad():
        for batch in trainloader:
            data = batch['data'].cuda()
            labels = batch['label'].cuda()
            original_indices = batch['index']

            output = model.forward_joint_warmup(data)
            logits = output.view(-1, int(output.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)
            logits_yes = logits[:, :, 0]

            current_epoch = epoch if epoch is not None else 0
            if current_epoch > 18:
                logits_no_mean = logits[:, :, 1:].mean(dim=2)
                prob_margin = torch.softmax(logits_yes - logits_no_mean, dim=1)
            else:
                prob_margin = torch.softmax(logits_yes, dim=1)

            score1 = prob_margin.max(dim=1).values
            score2 = prob_margin[torch.arange(data.shape[0]), labels]

            all_score1.append(score1.cpu())
            all_score2.append(score2.cpu())
            all_labels.append(labels.cpu())
            all_original_indices.append(original_indices.cpu())

    all_score1_np = torch.cat(all_score1, dim=0).numpy()
    all_score2_np = torch.cat(all_score2, dim=0).numpy()
    all_labels_np = torch.cat(all_labels, dim=0).numpy().astype(int)
    all_original_indices_np = torch.cat(all_original_indices, dim=0).numpy().astype(int)

    if epoch is not None and epoch > 0 and epoch % 10 == 0:
        cfg['id_num'] = int(cfg['id_num'] * 0.9)

    top_k_per_class_id = int(cfg.get('id_num'))
    top_k_per_class_clean = int(cfg.get('clean_num'))
    bottom_k_global = int(cfg.get('ood_num'))

    N_total = len(all_score1_np)
    final_sample_type = np.full(N_total, -1, dtype=int)
    unique_labels = np.unique(all_labels_np)

    all_top_k_indices_by_score2 = []
    for label in unique_labels:
        class_indices = np.where(all_labels_np == label)[0]
        if len(class_indices) == 0: continue
        class_score2 = all_score2_np[class_indices]
        k = min(top_k_per_class_clean, len(class_score2))
        if k <= 0: continue
        local_idx = np.argpartition(class_score2, -k)[-k:] if k < len(class_score2) else np.arange(len(class_score2))
        all_top_k_indices_by_score2.extend(class_indices[local_idx])

    if all_top_k_indices_by_score2:
        final_sample_type[np.array(all_top_k_indices_by_score2, dtype=int)] = 1

    all_top_k_indices_by_score1 = []
    for label in unique_labels:
        class_indices = np.where((all_labels_np == label) & (final_sample_type == -1))[0]
        if len(class_indices) == 0: continue
        class_score1 = all_score1_np[class_indices]
        k = min(top_k_per_class_id, len(class_score1))
        if k <= 0: continue
        local_idx = np.argpartition(class_score1, -k)[-k:] if k < len(class_score1) else np.arange(len(class_score1))
        all_top_k_indices_by_score1.extend(class_indices[local_idx])

    if all_top_k_indices_by_score1:
        final_sample_type[np.array(all_top_k_indices_by_score1, dtype=int)] = 0

    k_ood = min(bottom_k_global, N_total)
    if k_ood > 0:
        bottom_indices = np.argpartition(all_score1_np, k_ood)[:k_ood]
        final_sample_type[bottom_indices[final_sample_type[bottom_indices] == -1]] = 2

    return {
        'id': all_original_indices_np[final_sample_type == 0].tolist(),
        'id_clean': all_original_indices_np[final_sample_type == 1].tolist(),
        'noisy_ood': all_original_indices_np[final_sample_type == 2].tolist(),
        'unmarked': all_original_indices_np[final_sample_type == -1].tolist()
    }


def calculate_score1(model, data, n_nega_ctx):
    try:
        output = model.get_lora_logits(data)
    except:
        output = None

    if output is None:
        output = model.forward_joint_warmup(data)

    logits = output.view(-1, int(output.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)[:, :, 0]
    return torch.softmax(logits, dim=1).max(dim=1).values


def negative_prompt_training(model, trainloader, cfg, epoch, split_dict, prompt_optimizer, prompt_scheduler):
    from core.coteaching_utils import freeze_positive_prompt, unfreeze_negative_prompt

    n_nega_ctx = cfg.get('NEGA_CTX', 2)
    batch_size = cfg.get('batch_size', 256)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.train()
    freeze_positive_prompt(model)
    unfreeze_negative_prompt(model)

    id_loader = DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['id']), batch_size=batch_size,
                           shuffle=True)
    ood_loader = DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['noisy_ood']), batch_size=batch_size,
                            shuffle=True)

    id_iter, ood_iter = iter(id_loader), iter(ood_loader)
    total_loss, total_samples = 0.0, 0

    while True:
        try:
            id_batch = next(id_iter)
            x_id = id_batch['data'].to(device)
        except StopIteration:
            x_id = None

        try:
            ood_batch = next(ood_iter)
            x_ood = ood_batch['data'].to(device)
        except StopIteration:
            x_ood = None

        if x_id is None and x_ood is None: break

        prompt_optimizer.zero_grad()
        loss = torch.tensor(0.0, device=device)

        if x_id is not None:
            out = model.get_lora_logits(x_id) or model.forward_joint_warmup(x_id)
            l_neg = out.view(-1, int(out.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)[:, :, 1:].mean(dim=-1)
            loss += -(l_neg.mean(dim=-1) - torch.logsumexp(l_neg, dim=-1)).mean()

        if x_ood is not None:
            out = model.get_lora_logits(x_ood) or model.forward_joint_warmup(x_ood)
            struct = out.view(-1, int(out.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)
            s_pos = torch.logsumexp(struct[:, :, 0], dim=1)
            s_neg = torch.logsumexp(struct[:, :, 1:].reshape(x_ood.size(0), -1), dim=1)
            loss += F.softplus(s_pos - s_neg).mean()

        loss.backward()
        prompt_optimizer.step()

        b_size = (x_id.size(0) if x_id is not None else 0) + (x_ood.size(0) if x_ood is not None else 0)
        total_loss += loss.item() * b_size
        total_samples += b_size

    prompt_scheduler.step()
    return total_loss / total_samples if total_samples > 0 else 0.0, None


def train_joint_text_branch(model, optimizer, scheduler, trainloader, run, cfg, epoch=None, sample_indices=None,
                            model_states=None, classnames=None):
    from core.coteaching_utils import freeze_lora, unfreeze_prompt

    n_nega_ctx = cfg.get('NEGA_CTX', 2)
    batch_size = cfg.get('batch_size', 256)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    split_dict = sample_indices if sample_indices else unified_sample_selection(model, trainloader, cfg, epoch)

    freeze_lora(model)
    unfreeze_prompt(model)
    model.train()

    id_loader = DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['id']), batch_size=batch_size,
                           shuffle=True, drop_last=True)
    clean_loader = DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['id_clean']), batch_size=batch_size,
                              shuffle=True, drop_last=True)

    alpha, tau = cfg.get('mixup_alpha', 0.2), cfg.get('tau', 1.0)
    total_loss, total_samples = 0.0, 0

    for id_batch, clean_batch in zip(id_loader, itertools.cycle(clean_loader)):
        optimizer.zero_grad()
        x_id, x_clean, y_clean = id_batch['data'].to(device), clean_batch['data'].to(device), clean_batch['label'].to(
            device)

        out_clean = model.forward_joint_warmup(x_clean)
        logits_clean = out_clean.view(-1, int(out_clean.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)[:, :, 0]
        loss = F.cross_entropy(logits_clean / tau, y_clean)

        if alpha > 0:
            lam = max(np.random.beta(alpha, alpha), 1 - np.random.beta(alpha, alpha))
            x_mix = lam * x_clean + (1 - lam) * x_id[torch.randperm(x_id.size(0))]
            logits_mix = model.forward_joint_warmup(x_mix).view(-1, int(out_clean.shape[1] / (1 + n_nega_ctx)),
                                                                1 + n_nega_ctx)[:, :, 0]

            with torch.no_grad():
                logits_id = model.forward_joint_warmup(x_id).view(-1, int(out_clean.shape[1] / (1 + n_nega_ctx)),
                                                                  1 + n_nega_ctx)[:, :, 0]

            t_mix = (lam * F.softmax(logits_clean / tau, dim=1) + (1 - lam) * F.softmax(logits_id / tau,
                                                                                        dim=1)).detach()
            loss += 0.5 * -(t_mix * F.log_softmax(logits_mix / tau, dim=1)).sum(dim=1).mean()

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x_id.size(0)
        total_samples += x_id.size(0)

    scheduler.step()
    return total_loss / total_samples, split_dict


def train_joint_visual_branch(model, optimizer, scheduler, trainloader, run, cfg, epoch=None, sample_indices=None,
                              model_states=None, classnames=None):
    from core.coteaching_utils import unfreeze_lora, freeze_prompt

    n_nega_ctx = cfg.get('NEGA_CTX', 2)
    batch_size = cfg.get('batch_size', 256)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    split_dict = sample_indices if sample_indices else unified_sample_selection(model, trainloader, cfg, epoch)

    unfreeze_lora(model)
    freeze_prompt(model)
    model.train()

    id_loader = DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['id']), batch_size=batch_size,
                           shuffle=True, drop_last=True)
    clean_loader = DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['id_clean']), batch_size=batch_size,
                              shuffle=True, drop_last=True)

    alpha, tau = cfg.get('mixup_alpha', 0.2), cfg.get('tau', 1.0)
    total_loss, total_samples = 0.0, 0

    for id_batch, clean_batch in zip(id_loader, itertools.cycle(clean_loader)):
        optimizer.zero_grad()
        x_id, x_clean, y_clean = id_batch['data'].to(device), clean_batch['data'].to(device), clean_batch['label'].to(
            device)

        logits_clean = model.forward_joint_warmup(x_clean).view(-1, int(model.prompt_learner.n_cls), 1 + n_nega_ctx)[:,
                       :, 0]
        loss = F.cross_entropy(logits_clean / tau, y_clean)

        if alpha > 0:
            lam = max(np.random.beta(alpha, alpha), 1 - np.random.beta(alpha, alpha))
            x_mix = lam * x_clean + (1 - lam) * x_id[torch.randperm(x_id.size(0))]
            logits_mix = model.forward_joint_warmup(x_mix).view(-1, int(model.prompt_learner.n_cls), 1 + n_nega_ctx)[:,
                         :, 0]

            with torch.no_grad():
                logits_id = model.forward_joint_warmup(x_id).view(-1, int(model.prompt_learner.n_cls), 1 + n_nega_ctx)[
                            :, :, 0]

            t_mix = (lam * F.softmax(logits_clean / tau, dim=1) + (1 - lam) * F.softmax(logits_id / tau,
                                                                                        dim=1)).detach()
            loss += 0.5 * -(t_mix * F.log_softmax(logits_mix / tau, dim=1)).sum(dim=1).mean()

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x_id.size(0)
        total_samples += x_id.size(0)

    scheduler.step()
    return total_loss / total_samples, split_dict


def train_joint_all(model, optimizer, scheduler, trainloader, run, cfg, epoch=None, sample_indices=None,
                    model_states=None, classnames=None):
    from core.coteaching_utils import unfreeze_lora, unfreeze_prompt, unfreeze_negative_prompt

    unfreeze_lora(model)
    unfreeze_prompt(model)
    unfreeze_negative_prompt(model)
    model.train()

    n_nega_ctx, batch_size = cfg.get('NEGA_CTX', 2), cfg.get('batch_size', 256)
    alpha, tau = cfg.get('mixup_alpha', 0.2), cfg.get('tau', 1.0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    split_dict = sample_indices if sample_indices else unified_sample_selection(model, trainloader, cfg, epoch)

    id_loader = DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['id']), batch_size=batch_size,
                           shuffle=True, drop_last=True)
    clean_iter = itertools.cycle(
        DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['id_clean']), batch_size=batch_size,
                   shuffle=True, drop_last=True))
    ood_iter = itertools.cycle(
        DataLoader(JointTrainingDataset(trainloader.dataset, split_dict['noisy_ood']), batch_size=batch_size,
                   shuffle=True, drop_last=True)) if split_dict['noisy_ood'] else None

    total_loss, total_samples = 0.0, 0

    for id_batch in id_loader:
        optimizer.zero_grad()
        x_id = id_batch['data'].to(device)
        clean_batch = next(clean_iter)
        x_clean, y_clean = clean_batch['data'].to(device), clean_batch['label'].to(device)

        out_clean = model.forward_joint_warmup(x_clean)
        logits_clean = out_clean.view(-1, int(out_clean.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)[:, :, 0]
        loss = F.cross_entropy(logits_clean / tau, y_clean)

        if alpha > 0:
            lam = max(np.random.beta(alpha, alpha), 1 - np.random.beta(alpha, alpha))
            x_mix = lam * x_clean + (1 - lam) * x_id[torch.randperm(x_id.size(0))]
            logits_mix = model.forward_joint_warmup(x_mix).view(-1, int(out_clean.shape[1] / (1 + n_nega_ctx)),
                                                                1 + n_nega_ctx)[:, :, 0]
            with torch.no_grad():
                logits_id = model.forward_joint_warmup(x_id).view(-1, int(out_clean.shape[1] / (1 + n_nega_ctx)),
                                                                  1 + n_nega_ctx)[:, :, 0]
            t_mix = (lam * F.softmax(logits_clean / tau, dim=1) + (1 - lam) * F.softmax(logits_id / tau,
                                                                                        dim=1)).detach()
            loss += 0.5 * -(t_mix * F.log_softmax(logits_mix / tau, dim=1)).sum(dim=1).mean()

        out_id = model.forward_joint_warmup(x_id).view(-1, int(out_clean.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)
        l_neg_id = out_id[:, :, 1:].mean(dim=-1)
        loss += -(l_neg_id.mean(dim=-1) - torch.logsumexp(l_neg_id, dim=-1)).mean()

        if ood_iter:
            x_ood = next(ood_iter)['data'].to(device)
            out_ood = model.forward_joint_warmup(x_ood).view(-1, int(out_clean.shape[1] / (1 + n_nega_ctx)),
                                                             1 + n_nega_ctx)
            s_pos = torch.logsumexp(out_ood[:, :, 0], dim=1)
            s_neg = torch.logsumexp(out_ood[:, :, 1:].reshape(x_ood.size(0), -1), dim=1)
            loss += F.softplus(s_pos - s_neg).mean()

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x_id.size(0)
        total_samples += x_id.size(0)

    scheduler.step()
    return total_loss / total_samples, split_dict