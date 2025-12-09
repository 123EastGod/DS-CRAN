import argparse
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils import data as da
from torch.utils.data import random_split

def parse_args():
    parser = argparse.ArgumentParser(description='Enhanced Hybrid Model for Fault Diagnosis (Inductive Setting)')
    
    parser.add_argument('--source_data', type=str, required=True, help='Path to normalized source data (.npy)')
    parser.add_argument('--source_label', type=str, required=True, help='Path to source label (.npy)')
    parser.add_argument('--target_data', type=str, required=True, help='Path to normalized target data (.npy)')
    parser.add_argument('--target_label', type=str, required=True, help='Path to target label (.npy)')
    
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--nepoch', type=int, default=100, help='Max number of epochs')
    parser.add_argument('--lr', type=float, default=0.0003, help='Learning rate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    parser.add_argument('--target_train_ratio', type=float, default=0.8, 
                        help='Ratio of target data used for adaptation (Unsupervised). The rest is for Testing.')

    parser.add_argument('--num_classes', type=int, default=4, help='Number of fault classes')
    parser.add_argument('--sequence_length', type=int, default=4096, help='Input signal length')
    parser.add_argument('--input_channels', type=int, default=1, help='Input signal channels')
    
    parser.add_argument('--w_dann_dom', type=float, default=0.5, help='Weight for DANN domain loss')
    parser.add_argument('--w_cdan_dom', type=float, default=0.5, help='Weight for CDAN domain loss')
    parser.add_argument('--w_recon', type=float, default=0.04, help='Weight for reconstruction loss')
    parser.add_argument('--w_fusion', type=float, default=1.0, help='Weight for fusion classification loss')
    parser.add_argument('--w_consistency', type=float, default=0.5, help='Weight for consistency loss')
    parser.add_argument('--mask_ratio', type=float, default=0.05, help='Mask ratio for data augmentation')

    args = parser.parse_args()
    return args

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Dataset(da.Dataset):
    def __init__(self, X, y):
        self.Data = torch.from_numpy(X).float()
        self.Label = torch.from_numpy(y).long()
    def __getitem__(self, index):
        return self.Data[index], self.Label[index]
    def __len__(self):
        return len(self.Data)

def load_data(args):
    s_data = np.load(args.source_data)
    s_label = np.load(args.source_label)
    t_data = np.load(args.target_data)
    t_label = np.load(args.target_label)

    if len(s_label.shape) > 1 and s_label.shape[1] > 1: s_label = s_label.argmax(axis=-1)
    if len(t_label.shape) > 1 and t_label.shape[1] > 1: t_label = t_label.argmax(axis=-1)
        
    if len(s_data.shape) == 2: s_data = s_data[:, np.newaxis, :]
    elif len(s_data.shape) == 3 and s_data.shape[1] != args.input_channels:
        s_data = s_data.transpose(0, 2, 1)

    if len(t_data.shape) == 2: t_data = t_data[:, np.newaxis, :]
    elif len(t_data.shape) == 3 and t_data.shape[1] != args.input_channels:
        t_data = t_data.transpose(0, 2, 1)

    return Dataset(s_data, s_label), Dataset(t_data, t_label)

class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None
    
class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_ = lambda_
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)
    def set_lambda(self, lambda_):
        self.lambda_ = lambda_

class BasicBlock1D(nn.Module):
    expansion = 1
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        return self.relu(out)

class ResNet1D(nn.Module):
    def __init__(self, block, layers, input_channels=1, sequence_length=4096):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv1d(input_channels, 16, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm1d(16)
        self.relu = nn.ReLU(True)
        self.maxpool = nn.MaxPool1d(3, 2, 1)
        self.layer1 = self._make_layer(block, 16, layers[0])
        self.layer2 = self._make_layer(block, 32, layers[1], 2)
        self.layer3 = self._make_layer(block, 64, layers[2], 2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
    def _make_layer(self, block, channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, channels * block.expansion, 1, stride, bias=False),
                nn.BatchNorm1d(channels * block.expansion))
        layers = [block(self.in_channels, channels, stride, downsample)]
        self.in_channels = channels * block.expansion
        for _ in range(1, blocks): layers.append(block(self.in_channels, channels))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

class ClassConditionalDecoder1D(nn.Module):
    def __init__(self, feature_dim, num_classes, output_channels=1, sequence_length=4096):
        super().__init__()
        self.pre_pool_len = sequence_length // 16
        fc_out_features = 128
        self.fc = nn.Linear(feature_dim + num_classes, fc_out_features * self.pre_pool_len)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(fc_out_features, fc_out_features//2, 4, 2, 1), nn.BatchNorm1d(fc_out_features//2), nn.ReLU(True),
            nn.ConvTranspose1d(fc_out_features//2, fc_out_features//4, 4, 2, 1), nn.BatchNorm1d(fc_out_features//4), nn.ReLU(True),
            nn.ConvTranspose1d(fc_out_features//4, fc_out_features//8, 4, 2, 1), nn.BatchNorm1d(fc_out_features//8), nn.ReLU(True),
            nn.ConvTranspose1d(fc_out_features//8, output_channels, 4, 2, 1), nn.Tanh())
        self.fc_out_features = fc_out_features
    def forward(self, features, condition_vec):
        combined_input = torch.cat((features, condition_vec), dim=1)
        x = self.fc(combined_input)
        x = x.view(x.size(0), self.fc_out_features, self.pre_pool_len)
        return self.decoder(x)

class EnhancedHybridModel(nn.Module):
    def __init__(self, num_classes, input_channels, sequence_length):
        super().__init__()
        feature_dim = 64
        self.dann_extractor = ResNet1D(BasicBlock1D, [2,2,2], input_channels, sequence_length)
        self.dann_classifier = nn.Sequential(nn.Linear(feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.7), nn.Linear(256, num_classes))
        self.dann_discriminator = nn.Sequential(GradientReversalLayer(), nn.Linear(feature_dim, 1024), nn.ReLU(True), nn.Dropout(0.5), nn.Linear(1024, 1))
        self.cdan_extractor = ResNet1D(BasicBlock1D, [2,2,2], input_channels, sequence_length)
        self.cdan_classifier = nn.Sequential(nn.Linear(feature_dim, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.7), nn.Linear(256, num_classes))
        self.cdan_discriminator = nn.Sequential(GradientReversalLayer(), nn.Linear(feature_dim * num_classes, 1024), nn.ReLU(True), nn.Dropout(0.5), nn.Linear(1024, 1))
        self.decoder = ClassConditionalDecoder1D(feature_dim, num_classes, input_channels, sequence_length)
        self.fusion_classifier = nn.Sequential(nn.Linear(feature_dim * 2, 256), nn.BatchNorm1d(256), nn.ReLU(True), nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        f_dann = self.dann_extractor(x)
        f_cdan = self.cdan_extractor(x)
        logits_dann = self.dann_classifier(f_dann)
        logits_cdan = self.cdan_classifier(f_cdan)
        f_fused = torch.cat((f_dann, f_cdan), dim=1)
        logits_fused = self.fusion_classifier(f_fused)
        return {"f_dann": f_dann, "logits_dann": logits_dann, "f_cdan": f_cdan, "logits_cdan": logits_cdan, "logits_fused": logits_fused}

    def set_lambda(self, lambda_val):
        self.dann_discriminator[0].set_lambda(lambda_val)
        self.cdan_discriminator[0].set_lambda(lambda_val)

def augment_signal(data_tensor, mask_ratio=0.05):
    augmented_data = data_tensor.clone()
    batch_size, _, seq_len = augmented_data.shape
    if mask_ratio > 0 and seq_len > 0:
        mask_len = int(seq_len * mask_ratio)
        if mask_len > 0:
            for i in range(batch_size):
                start = random.randint(0, seq_len - mask_len)
                augmented_data[i, :, start:start+mask_len] = 0
    return augmented_data

def train(model, source_loader, target_loader, optimizer, criteria, args, epoch, device):
    model.train()
    p = float(epoch) / args.nepoch
    lambda_grl = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0
    model.set_lambda(lambda_grl)
    
    avg_losses = {'total': 0, 'cls': 0, 'dom': 0, 'recon': 0}
    iter_source, iter_target = iter(source_loader), iter(target_loader)
    num_iter = min(len(source_loader), len(target_loader))
    
    for _ in range(num_iter):
        s_data, s_labels = next(iter_source)
        t_data, _ = next(iter_target)
        s_data, s_labels, t_data = s_data.to(device), s_labels.to(device), t_data.to(device)
        
        optimizer.zero_grad()
        
        all_data = torch.cat((s_data, t_data), 0)
        all_data_aug = augment_signal(all_data, mask_ratio=args.mask_ratio)
        
        out_s = model(s_data)
        out_t = model(t_data)
        f_dann_aug = model.dann_extractor(all_data_aug)
        
        loss_cls_dann = criteria['class'](out_s['logits_dann'], s_labels)
        loss_cls_cdan = criteria['class'](out_s['logits_cdan'], s_labels)
        loss_cls_fused = criteria['class'](out_s['logits_fused'], s_labels)
        
        domain_labels = torch.cat((torch.zeros(len(s_data), device=device), torch.ones(len(t_data), device=device))).float()
        all_f_dann = torch.cat((out_s['f_dann'], out_t['f_dann']), 0)
        loss_dom_dann = criteria['domain'](model.dann_discriminator(all_f_dann).squeeze(), domain_labels)
        
        s_softmax_cdan = F.softmax(out_s['logits_cdan'], dim=1)
        t_softmax_cdan = F.softmax(out_t['logits_cdan'], dim=1)
        s_cond_feat = torch.bmm(s_softmax_cdan.unsqueeze(2), out_s['f_cdan'].unsqueeze(1)).view(len(s_data), -1)
        t_cond_feat = torch.bmm(t_softmax_cdan.unsqueeze(2), out_t['f_cdan'].unsqueeze(1)).view(len(t_data), -1)
        all_cond_feat = torch.cat((s_cond_feat, t_cond_feat), 0)
        loss_dom_cdan = criteria['domain'](model.cdan_discriminator(all_cond_feat).squeeze(), domain_labels)
        
        s_labels_one_hot = F.one_hot(s_labels, num_classes=args.num_classes).float()
        s_reconstructed = model.decoder(out_s['f_cdan'], s_labels_one_hot)
        t_reconstructed = model.decoder(out_t['f_cdan'], t_softmax_cdan.detach())
        loss_recon = criteria['recon'](torch.cat((s_reconstructed, t_reconstructed), 0), all_data)
        
        loss_consistency = F.mse_loss(f_dann_aug, all_f_dann.detach())
        
        loss = (loss_cls_dann + loss_cls_cdan + args.w_fusion * loss_cls_fused) + \
               (args.w_dann_dom * loss_dom_dann + args.w_cdan_dom * loss_dom_cdan) + \
               (args.w_recon * loss_recon) + (args.w_consistency * loss_consistency)
        
        loss.backward()
        optimizer.step()
        
        avg_losses['total'] += loss.item()
        avg_losses['cls'] += loss_cls_fused.item()
        avg_losses['dom'] += (loss_dom_dann + loss_dom_cdan).item()
        avg_losses['recon'] += loss_recon.item()

    return {k: v / num_iter for k, v in avg_losses.items()}

def test(model, target_loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in target_loader:
            data, target = data.to(device), target.to(device)
            out = model(data)
            _, predicted = torch.max(out['logits_fused'], 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    return 100. * correct / total


if __name__ == '__main__':
    
    args = parse_args()
    
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    Train_source, Full_Target = load_data(args)
    
    total_target_len = len(Full_Target)
    train_target_len = int(total_target_len * args.target_train_ratio)
    test_target_len = total_target_len - train_target_len
    
    Target_Adapt, Target_Eval = random_split(
        Full_Target, 
        [train_target_len, test_target_len],
        generator=torch.Generator().manual_seed(args.seed)
    )
    
    print(f"Mode: Inductive Domain Adaptation")
    print(f"Target Split Ratio: {args.target_train_ratio} (Train/Adapt) | {1 - args.target_train_ratio:.1f} (Test)")
    print(f"Source Data Size: {len(Train_source)}")
    print(f"Target Adaptation Size (Unlabeled Training): {len(Target_Adapt)}")
    print(f"Target Evaluation Size (Held-out Testing):   {len(Target_Eval)}")

    source_loader = da.DataLoader(Train_source, batch_size=args.batch_size, shuffle=True, drop_last=True)
    target_loader_train = da.DataLoader(Target_Adapt, batch_size=args.batch_size, shuffle=True, drop_last=True)
    target_loader_test = da.DataLoader(Target_Eval, batch_size=args.batch_size, shuffle=False)

    model = EnhancedHybridModel(num_classes=args.num_classes, 
                                input_channels=args.input_channels, 
                                sequence_length=args.sequence_length).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criteria = {'class': nn.CrossEntropyLoss(), 'domain': nn.BCEWithLogitsLoss(), 'recon': nn.MSELoss()}

    print("Starting training...")
    print(f"{'Epoch':<6} | {'Total Loss':<12} | {'Cls Loss':<10} | {'Dom Loss':<10} | {'Recon Loss':<12}")
    print("-" * 65)
    
    for epoch in range(args.nepoch):
        train_losses = train(model, source_loader, target_loader_train, optimizer, criteria, args, epoch, device)
        print(f"{epoch+1:<6} | {train_losses['total']:<12.4f} | {train_losses['cls']:<10.4f} | {train_losses['dom']:<10.4f} | {train_losses['recon']:<12.4f}")

    print("-" * 65)
    print("Training Finished.")
    
    print("Evaluating on the test set...")
    final_test_acc = test(model, target_loader_test, device)
    
    print(f"Final Test Accuracy (after {args.nepoch} epochs): {final_test_acc:.2f}%")