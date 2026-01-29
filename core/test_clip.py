import os
import os.path as osp
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
import sklearn.metrics as sk
from core import evaluation
from transformers import CLIPTokenizer
from transformers import CLIPModel
import time
import pdb
import matplotlib.pyplot as plt


def test_clip(net, criterion, testloader, outloader, epoch=None, **options):
    correct, total = 0, 0
    torch.cuda.empty_cache()

    _pred_k, _pred_u, _labels = [], [], []
    known_number = {}
    correct_number = {}
    all_results = {}
    with torch.no_grad():
        for data, labels in testloader:
            if options['use_gpu']:
                data, labels = data.cuda(), labels.cuda()

            with torch.set_grad_enabled(False):
                logits, _ = net(data)
                predictions = logits.data.max(1)[1]
                total += labels.size(0)
                correct += (predictions == labels.data).sum()
                for i in range(len(labels.data)):
                    if labels.data[i].item() not in known_number.keys():
                        known_number[labels.data[i].item()] = 0
                        correct_number[labels.data[i].item()] = 0
                        all_results[labels.data[i].item()] = {}
                    if predictions[i].item() not in all_results[labels.data[i].item()].keys():
                        all_results[labels.data[i].item()][predictions[i].item()] = 0
                    all_results[labels.data[i].item()][predictions[i].item()] += 1
                    known_number[labels.data[i].item()] += 1
                    if predictions[i] == labels.data[i]:
                        correct_number[labels.data[i].item()] += 1

                _pred_k.append(logits.data.cpu().numpy())
                _labels.append(labels.data.cpu().numpy())

        for batch_idx, (data, labels) in enumerate(outloader):
            if options['use_gpu']:
                data, labels = data.cuda(), labels.cuda()

            with torch.set_grad_enabled(False):
                logits, _ = net(data)
                ood_score = logits.data.cpu().numpy()

    acc = float(correct) * 100. / float(total)
    print('Acc: {:.5f}'.format(acc))

    _pred_k = np.concatenate(_pred_k, 0)
    _pred_u = np.concatenate(_pred_u, 0)
    _labels = np.concatenate(_labels, 0)

    x1, x2 = np.max(_pred_k, axis=1), np.max(_pred_u, axis=1)
    results = evaluation.metric_ood(x1, x2)['Bas']

    _oscr_socre = evaluation.compute_oscr(_pred_k, _pred_u, _labels)

    results['ACC'] = acc
    results['OSCR'] = _oscr_socre * 100.

    return results


def compute_fpr95(ood_labels, ood_scores):
    fpr, tpr, thresholds = roc_curve(ood_labels, ood_scores)
    target = 0.95
    idx = np.argmin(np.abs(tpr - target))
    return fpr[idx], fpr, tpr, thresholds


def ensure_local_layout(logits_local, n_classes):
    if logits_local is None:
        return None
    if logits_local.ndim == 4:
        if logits_local.shape[-1] == n_classes:
            return logits_local
        if logits_local.shape[1] == n_classes:
            return logits_local.permute(0, 2, 3, 1)
    raise ValueError(f"Unrecognized logits_local shape {logits_local.shape} for n_classes={n_classes}")


def agreeing_to_differ(logits, tau=1.0):
    B, C, n_total = logits.shape
    n_neg_ctx = n_total - 1

    logits_yes = logits[:, :, 0]
    logits_no = logits[:, :, 1:]

    logits_yes_exp = logits_yes.unsqueeze(-1)
    p_no = torch.exp(logits_no).sum(dim=-1) / (torch.exp(logits_yes) + torch.exp(logits_no).sum(dim=-1))

    p_yes = F.softmax(logits_yes, dim=-1)

    p_C_plus_1 = 1 - torch.sum((1 - p_no) * p_yes, dim=-1)

    max_p_id, _ = torch.max(p_yes, dim=-1)
    is_id = (p_C_plus_1 <= max_p_id).long()
    return is_id, p_yes, p_no, p_C_plus_1


def compute_probs_allneg(logits_global, logits_local=None, n_nega_ctx=4, tau=1.0):
    B = logits_global.shape[0]
    total = logits_global.shape[1]
    C = total // (1 + n_nega_ctx)
    g = logits_global.view(B, C, 1 + n_nega_ctx)
    logits_yes = g[:, :, 0]
    logits_no = g[:, :, 1:]

    neg_flat = logits_no.reshape(B, -1)

    concat = torch.cat([logits_yes / tau, neg_flat / tau], dim=1)
    denom = torch.logsumexp(concat, dim=1, keepdim=True)
    probs_g = torch.exp(logits_yes / tau - denom)

    if logits_local is None:
        return probs_g, None

    l = logits_local.view(B, -1, C, 1 + n_nega_ctx)
    logits_yes_l = l[:, :, :, 0]
    logits_no_l = l[:, :, :, 1:]

    B2, M, C2 = logits_yes_l.shape
    neg_flat_l = logits_no_l.reshape(B2, M, -1)
    concat_l = torch.cat([logits_yes_l / tau, neg_flat_l / tau], dim=2)
    denom_l = torch.logsumexp(concat_l, dim=2, keepdim=True)
    probs_l = torch.exp(logits_yes_l / tau - denom_l)

    return probs_g, probs_l


def gl_mcm_score(logits_global, logits_local, logits_global_neg, pooling="max", n_nega_ctx=2, temperature=1):
    lambda_local = 0
    B, spatial_dim, total_logits = logits_local.shape
    C = total_logits // (1 + n_nega_ctx)
    logits_reshaped = logits_global.view(B, C, 1 + n_nega_ctx)
    logits_l = logits_local.view(B, spatial_dim, C, 1 + n_nega_ctx)

    pos_logits, neg_logits = logits_reshaped[:, :, 0], logits_reshaped[:, :, 1:]
    pos_logits_l, neg_logits_l = logits_l[:, :, :, 0], logits_l[:, :, :, 1:]

    diff_logits = pos_logits - neg_logits.mean(dim=-1)
    diff_logits_l = pos_logits_l - neg_logits_l.mean(dim=-1)

    probs_g = F.softmax(diff_logits / temperature, dim=-1)
    probs_l = F.softmax(diff_logits_l / temperature, dim=-1)

    probs_g = probs_g.detach().cpu().numpy()
    probs_l = probs_l.detach().cpu().numpy()

    scores = -np.max(probs_g, axis=1) - np.max(probs_l, axis=(1, 2)) * lambda_local

    return scores


def compute_auroc(scores, is_open):
    labels = is_open.astype(int)
    auroc = roc_auc_score(labels, scores)
    return auroc


def fpr_at_95tpr(scores, is_open):
    labels = is_open.astype(int)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    idx = np.argmin(np.abs(tpr - 0.95))
    return fpr[idx]


def my_test_nega_clip1(net, criterion, testloader, epoch=None, **options):
    net.eval()
    all_preds = []
    all_labels = []
    all_is_open = []
    all_scores = []
    with torch.no_grad():
        prompts = net.prompt_learner()
        tokenized_prompts = net.tokenized_prompts
        text_features = net.text_encoder(prompts, tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        global_neg_features = net.text_encoder.encode_global_neg(net.global_neg_ctx, net.global_neg_tokenized_prompts)
        global_neg_features = global_neg_features / global_neg_features.norm(dim=-1, keepdim=True)

        torch.cuda.empty_cache()
        tqdm_object = tqdm(testloader, total=len(testloader))

        for batch_idx, batch in enumerate(tqdm_object):
            images = batch['data'].cuda()
            clean_labels = batch['clean_label'].cuda()
            is_open = batch['is_open'].cuda()

            logits_global, logits_local, _ = net.forward_test(images, text_features)
            logits_neg_global = net.forward_global(images, global_neg_features)

            n_nega_ctx = options['NEGA_CTX']
            softmax_logits = F.softmax(logits_global, dim=1)
            softmax_logits = softmax_logits.view(-1, int(softmax_logits.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)

            softmax_logits_posi = softmax_logits[:, :, 0]
            predictions = softmax_logits_posi.data.max(1)[1]

            scoers = gl_mcm_score(logits_global, logits_local, logits_neg_global, n_nega_ctx=n_nega_ctx)

            all_preds.append(predictions.detach().cpu().numpy())
            all_labels.append(clean_labels.cpu().numpy())
            all_is_open.append(is_open.cpu().numpy())
            all_scores.append(scoers)

        all_is_open = np.concatenate(all_is_open)
        all_scores = np.concatenate(all_scores)
        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)

        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

        id_mask = (all_is_open == 0)
        precision = precision_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        recall = recall_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        f1 = f1_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        acc = accuracy_score(all_labels[id_mask], all_preds[id_mask])

        print("=" * 60)
        print("ID Classification: Acc=%.4f, P=%.4f, R=%.4f, F1=%.4f" % (acc, precision, recall, f1))
        auroc = compute_auroc(all_scores, all_is_open)
        fpr95 = fpr_at_95tpr(all_scores, all_is_open)
        print(f"GL-MCM OOD Detection: AUROC={auroc:.4f}, FPR95={fpr95:.4f}")

        results = {
            'ID': {'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1},
            'OOD': {'auroc': auroc, 'fpr95': fpr95}
        }
    return results, all_scores


def my_test_nega_clip(net, testloader):
    net.eval()
    all_preds = []
    all_labels = []
    all_is_open = []
    all_scores = []
    with torch.no_grad():
        prompts = net.prompt_learner()
        tokenized_prompts = net.tokenized_prompts
        text_features = net.text_encoder(prompts, tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        torch.cuda.empty_cache()
        tqdm_object = tqdm(testloader, total=len(testloader))

        for batch_idx, batch in enumerate(tqdm_object):
            images = batch['data'].cuda()
            clean_labels = batch['clean_label'].cuda()
            is_open = batch['is_open'].cuda()
            logits_global, logits_local, _ = net.forward_test(images, text_features)

            softmax_logits = F.softmax(logits_global, dim=1)
            n_nega_ctx = 2
            softmax_logits = softmax_logits.view(-1, int(softmax_logits.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)
            softmax_logits_posi = softmax_logits[:, :, 0]
            predictions = softmax_logits_posi.data.max(1)[1]

            scoers = gl_mcm_score(logits_global, logits_local, n_nega_ctx)

            all_preds.append(predictions.detach().cpu().numpy())
            all_labels.append(clean_labels.cpu().numpy())
            all_is_open.append(is_open.cpu().numpy())
            all_scores.append(scoers)

        all_is_open = np.concatenate(all_is_open)
        all_scores = np.concatenate(all_scores)
        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)

        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
        id_mask = (all_is_open == 0)
        precision = precision_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        recall = recall_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        f1 = f1_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        acc = accuracy_score(all_labels[id_mask], all_preds[id_mask])

        auroc = compute_auroc(all_scores, all_is_open)
        fpr95 = fpr_at_95tpr(all_scores, all_is_open)

        results = {
            'ID': {'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1},
            'OOD': {'auroc': auroc, 'fpr95': fpr95}
        }
    return results


def my_test_clip(net, testloader):
    net.eval()
    all_preds = []
    all_labels = []
    all_is_open = []
    with torch.no_grad():
        torch.cuda.empty_cache()
        tqdm_object = tqdm(testloader, total=len(testloader))

        for batch_idx, batch in enumerate(tqdm_object):
            images = batch['data'].cuda()
            clean_labels = batch['clean_label'].cuda()
            is_open = batch['is_open'].cuda()
            logits_global = net.get_original_logits(images)

            softmax_logits = F.softmax(logits_global, dim=1)
            n_nega_ctx = 2
            softmax_logits = softmax_logits.view(-1, int(softmax_logits.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)
            softmax_logits_posi = softmax_logits[:, :, 0]
            predictions = softmax_logits_posi.data.max(1)[1]

            all_preds.append(predictions.detach().cpu().numpy())
            all_labels.append(clean_labels.cpu().numpy())
            all_is_open.append(is_open.cpu().numpy())

        all_is_open = np.concatenate(all_is_open)
        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

        id_mask = (all_is_open == 0)
        precision = precision_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        recall = recall_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        f1 = f1_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        acc = accuracy_score(all_labels[id_mask], all_preds[id_mask])

        results = {'ID': {'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1}}
    return results


def my_test_noOOD(net, testloader, **options):
    net.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        torch.cuda.empty_cache()
        tqdm_object = tqdm(testloader, total=len(testloader))

        for batch_idx, batch in enumerate(tqdm_object):
            images = batch['data'].cuda()
            clean_labels = batch['clean_label'].cuda()
            logits_clean = net.get_lora_logits(images)

            n_nega_ctx = 2
            softmax_logits = F.softmax(logits_clean, dim=1)
            softmax_logits = softmax_logits.view(-1, int(softmax_logits.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)
            softmax_logits_posi = softmax_logits[:, :, 0]

            predictions = softmax_logits_posi.data.max(1)[1]
            all_preds.append(predictions.detach().cpu().numpy())
            all_labels.append(clean_labels.cpu().numpy())

        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
        precision = precision_score(all_labels, all_preds, average='macro')
        recall = recall_score(all_labels, all_preds, average='macro')
        f1 = f1_score(all_labels, all_preds, average='macro')
        acc = accuracy_score(all_labels, all_preds)

        results = {'ID': {'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1}}
    return results


def my_test_lora(net, testloader, **options):
    net.eval()
    all_preds = []
    all_labels = []
    all_is_open = []
    with torch.no_grad():
        torch.cuda.empty_cache()
        tqdm_object = tqdm(testloader, total=len(testloader))

        for batch_idx, batch in enumerate(tqdm_object):
            images = batch['data'].cuda()
            clean_labels = batch['clean_label'].cuda()
            is_open = batch['is_open'].cuda()
            logits_clean = net.get_lora_logits(images)

            n_nega_ctx = 2
            softmax_logits = F.softmax(logits_clean, dim=1)
            softmax_logits = softmax_logits.view(-1, int(softmax_logits.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)
            softmax_logits_posi = softmax_logits[:, :, 0]

            predictions = softmax_logits_posi.data.max(1)[1]

            all_preds.append(predictions.detach().cpu().numpy())
            all_labels.append(clean_labels.cpu().numpy())
            all_is_open.append(is_open.cpu().numpy())

        all_is_open = np.concatenate(all_is_open)
        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
        id_mask = (all_is_open == 0)
        precision = precision_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        recall = recall_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        f1 = f1_score(all_labels[id_mask], all_preds[id_mask], average='macro')
        acc = accuracy_score(all_labels[id_mask], all_preds[id_mask])

        results = {'ID': {'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1}}
    return results


def my_test_resnet(net, testloader, **options):
    net.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        torch.cuda.empty_cache()
        tqdm_object = tqdm(testloader, total=len(testloader))

        for batch_idx, batch in enumerate(tqdm_object):
            images = batch['data'].cuda()
            clean_labels = batch['clean_label'].cuda()
            logits_clean = net(images)

            n_nega_ctx = 2
            softmax_logits = F.softmax(logits_clean, dim=1)
            softmax_logits = softmax_logits.view(-1, int(softmax_logits.shape[1] / (1 + n_nega_ctx)), 1 + n_nega_ctx)
            softmax_logits_posi = softmax_logits[:, :, 0]

            predictions = softmax_logits_posi.data.max(1)[1]
            all_preds.append(predictions.detach().cpu().numpy())
            all_labels.append(clean_labels.cpu().numpy())

        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)
        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
        precision = precision_score(all_labels, all_preds, average='macro')
        recall = recall_score(all_labels, all_preds, average='macro')
        f1 = f1_score(all_labels, all_preds, average='macro')
        acc = accuracy_score(all_labels, all_preds)

        results = {'ID': {'acc': acc, 'precision': precision, 'recall': recall, 'f1': f1}}
    return results

