import pdb

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def agreeing_to_differ(logits, tau=1.0):
    """
    ATD OOD detection, strictly implemented according to CLIPN paper formulas 4 and 8-9
    logits: [B, n_class, 1+n_neg_ctx]
        logits[:,:,0]   -> yes prompt (positive text)
        logits[:,:,1:]  -> no prompts (negative text)
    tau: temperature parameter
    Returns:
        is_id: [B] 1=ID, 0=OOD
        p_yes: [B, n_class] positive text probability
        p_no: [B, n_class] negative text probability (formula 4)
        p_C_plus_1: [B] unknown class probability (formula 8)
    """
    B, C, n_total = logits.shape
    n_neg_ctx = n_total - 1

    # 1. Split yes / no logits
    logits_yes = logits[:, :, 0]          # [B, C]
    logits_no  = logits[:, :, 1:]         # [B, C, n_neg_ctx]

    # 2. Calculate p_no_ij in formula 4
    # p_no_ij = exp(<fi, gno_j>/tau) / (exp(<fi, gj>/tau) + exp(<fi, gno_j>/tau))
    # logits are already <fi, g>/tau
    logits_yes_exp = logits_yes.unsqueeze(-1)              # [B, C, 1]
    p_no = torch.exp(logits_no).sum(dim=-1) / (torch.exp(logits_yes) + torch.exp(logits_no).sum(dim=-1))

    # 3. ID class probabilities
    p_yes = F.softmax(logits_yes, dim=-1)                 # [B, C]

    # 4. Calculate unknown class probability p_{C+1} (formula 8)
    p_C_plus_1 = 1 - torch.sum((1 - p_no) * p_yes, dim=-1)  # [B]

    # 5. OOD detection (formula 9)
    max_p_id, _ = torch.max(p_yes, dim=-1)
    is_id = (p_C_plus_1 <= max_p_id).long()  # 1=ID, 0=OOD
    return is_id, p_yes, p_no, p_C_plus_1



import torch
from typing import List, Tuple

def compute_grad_norms_on_params(losses: List[torch.Tensor],
                                 params: List[torch.nn.Parameter],
                                 retain_graph: bool = True,
                                 to_cpu: bool = True
                                ) -> Tuple[List[float], List[torch.Tensor]]:
    """
    Calculate the gradient L2 norm of each scalar loss on given params and return flattened grad vectors (detached).
    losses: [L1, L2, ...] each is a scalar torch.Tensor (unweighted)
    params: list of parameters you want to monitor (e.g., list(model.prompt_learner.parameters()))
    retain_graph: set True if total_loss.backward() will be called later (uses additional GPU memory)
    to_cpu: whether to move returned flat grad vectors to CPU (for printing/saving)
    Returns:
      grad_norms: list of floats (L2 norm)
      grad_vecs: list of 1D torch.Tensor (detached, on CPU if to_cpu=True)
    """
    params = [p for p in params if p.requires_grad]
    grad_norms = []
    grad_vecs = []
    device = params[0].device if len(params) else torch.device('cpu')

    for L in losses:
        grads = torch.autograd.grad(L, params, retain_graph=retain_graph, create_graph=False)
        # Concatenate flat vectors and calculate sum of squares
        flat_list = []
        sqsum = 0.0
        for g in grads:
            if g is None:
                continue
            g_det = g.detach()
            flat_list.append(g_det.reshape(-1))
            # Move sum of squares to CPU for accumulation to avoid GPU memory growth (for large number of parameters)
            sqsum += float((g_det ** 2).sum().cpu())
        if len(flat_list) > 0:
            flat_vec = torch.cat(flat_list)
            if to_cpu:
                flat_vec_out = flat_vec.cpu().detach()
            else:
                flat_vec_out = flat_vec.detach()
            grad_norm = sqsum ** 0.5
        else:
            flat_vec_out = torch.zeros(0)
            grad_norm = 0.0
        grad_norms.append(grad_norm)
        grad_vecs.append(flat_vec_out)

    return grad_norms, grad_vecs












def default_augment_fn(x_batch):
    # x_batch: torch.Tensor [B, C, H, W], device-agnostic
    # simple random horizontal flip per image with p=0.5
    B = x_batch.size(0)
    flipped = x_batch.flip(dims=[3])  # horizontal flip
    mask = (torch.rand(B, device=x_batch.device) < 0.5).float().view(B, 1, 1, 1)
    return mask * flipped + (1.0 - mask) * x_batch

def save_nega_prompt_model(model, save_path):
    state_dict = {}
    for k, v in model.state_dict().items():
        state_dict[k] = v.cpu()
    torch.save({
        'model_state_dict': state_dict,
        'ctx_positive': model.prompt_learner.ctx_positive.cpu(),
        'ctx_negative': model.prompt_learner.ctx_negative.cpu(),
    }, save_path)





def train_stage1(net, optimizer, scheduler, trainloader, run, epoch=None,  **options):
    print("start training: stage1")
    import pdb
    from utils import AverageMeter
    losses = AverageMeter()
    loss_all = 0
    n_nega_ctx = options['NEGA_CTX']
    for batch_idx, batch in enumerate(trainloader):
        data = batch['data']
        labels = batch['label']
        if options['use_gpu']:
            data, labels = data.cuda(), labels.cuda()
             
        with torch.set_grad_enabled(True):
            # output = net.get_lora_logits(data)
            output = net(data)
            # output.shape = [batch_size, nclass * 1+n_nega_ctx]
            output_posi = output.view(-1, int(output.shape[1]/(1+n_nega_ctx)), 1+n_nega_ctx)[:, :, 0]
            
            loss_positive = F.cross_entropy(output_posi, labels)
            loss = loss_positive

            net.zero_grad()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
    
        losses.update(loss.item(), labels.size(0))
        # print(f"Epoch Loss Averages: L_NPD={loss_NPD_meter.avg:.4f}, L_NND={loss_NND_meter.avg:.4e}, L_ITB={loss_ITB_meter.avg:.4f}")
        # if (batch_idx+1) % options['print_freq'] == 0:
        #     print("Batch {}/{}\t Loss {:.6f} ({:.6f})" \
        #           .format(batch_idx+1, len(trainloader), losses.val, losses.avg))
        
        loss_all += losses.avg
    run.log({'loss': loss_all}, step=epoch)

    return loss_all

def freeze_lora(model):
    for name, param in model.named_parameters():
        if 'clean' in name:
            param.requires_grad = False
    print("✓ Frozen all LoRA parameters")


def unfreeze_lora(model):
    for name, param in model.named_parameters():
        if "clean" in name:
            param.requires_grad = True
    print("✓ Unfrozen all LoRA parameters")

def freeze_prompt(model):
    for name, param in model.named_parameters():
        if "prompt_learner" in name:
            param.requires_grad = False
    print("✓ Frozen all prompt parameters")


def unfreeze_prompt(model):
    """解冻文本端的正负提示词参数（根据NegaPromptCLIP的结构）"""
    for name, param in model.named_parameters():
        if "prompt_learner" in name:
            param.requires_grad = True
            print(name)
    print("✓ Unfrozen all prompt parameters")

from datetime import datetime

def training_main_loop(model, trainloader, testloader, run, options):

    lora_params = [p for name, p in model.named_parameters() if ("A_clean" in name or "B_clean" in name)]
    text_params = [p for name, p in model.named_parameters() if "prompt_learner" in name]
    optimizer_text = torch.optim.SGD(text_params, lr=5e-4, momentum=0.9)
    optimizer_lora = torch.optim.SGD(lora_params, lr=options['lr'], momentum=0.9)

    scheduler_text = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_text, T_max=40, eta_min=1e-5
    )

    scheduler_lora = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_lora, T_max=40, eta_min=3e-5
    )






    max_epoch = options['max_epoch']
    results = my_test_nega_clip(model, testloader)
    # best_acc = results['ID']['acc']
    best_acc = 0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ""


    unfreeze_lora(model)
    freeze_prompt(model)
    for epoch in range(1, max_epoch):
        print("==> Epoch {}/{}".format(epoch, max_epoch))
        avg_loss = train_stage1(model, optimizer_lora, scheduler_lora, trainloader, run, epoch=epoch, **options)
        results = my_test_lora(model, testloader)
        run.log({'acc': results['ID']['acc']})
        run.log({'visual_loss': avg_loss})
        if results['ID']['acc'] > best_acc:
            best_acc = results['ID']['acc']
            print(f"epoch: {epoch} best_acc: {best_acc}")
            save_nega_prompt_model(model, path)
            print(path)
    print(f"best_acc: {best_acc}")

    # freeze_lora(model)
    # unfreeze_prompt(model)
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(f"Parameter name: {name}")
    # for epoch in range(1, max_epoch):
    #     print("==> Epoch {}/{}".format(epoch, max_epoch))
    #     avg_loss = train_stage1(model, optimizer_text, scheduler_text, trainloader, run, epoch=epoch, **options)
    #     results = my_test_lora(model, testloader)
    #     run.log({'acc': results['ID']['acc']})
    #     run.log({'text_loss': avg_loss})
    #     if results['ID']['acc'] > best_acc and options['stage'] == 1:
    #         best_acc = results['ID']['acc']
    #         print(f"epoch: {epoch} best_acc: {best_acc}")
    #         save_nega_prompt_model(model, path)



def training_main_loop1(model, trainloader, testloader, run, options):

    visual_params = []
    text_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if "prompt_learner" in name or "ctx" in name:
            text_params.append(param)
        else:
            visual_params.append(param)

    print(f"\n[Optimizer Setup] Visual Params: {len(visual_params)} tensors")
    print(f"[Optimizer Setup] Text Params: {len(text_params)} tensors")



    visual_lr = 1e-5
    text_lr = 1e-3

    param_groups = [
        {'params': visual_params, 'lr': visual_lr, 'name': 'visual'},
        {'params': text_params, 'lr': text_lr, 'name': 'text'}
    ]

    optimizer = torch.optim.SGD(param_groups, momentum=0.9, weight_decay=5e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=options['max_epoch'], eta_min=1e-6
    )


    print("开始测试")
    max_epoch = options['max_epoch']

    results = my_test_resnet(model, testloader)
    best_acc = results['ID']['acc']
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    path = ""

    freeze_prompt(model)
    print("-" * 30)
    print("Learnable Parameters Check:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f" -> {name}: {tuple(param.shape)}")
    print("-" * 30)

    for epoch in range(1, max_epoch + 1):
        print(f"==> Epoch {epoch}/{max_epoch}")

        avg_loss = train_stage1(model, optimizer, scheduler, trainloader, run, epoch=epoch, **options)


        results = my_test_resnet(model, testloader)

        acc = results['ID']['acc']
        run.log({'acc': acc})
        run.log({'visual_loss': avg_loss})
        run.log({'lr_visual': optimizer.param_groups[0]['lr']})  # 记录一下视觉端的LR

        if acc > best_acc:
            best_acc = acc
            print(f"Epoch: {epoch} | New Best Acc: {best_acc:.2f}%")
            save_nega_prompt_model(model, path)
            print(f"Model saved to {path}")

    print(f"Final Best Acc: {best_acc:.2f}%")




