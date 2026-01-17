import json
import os

import numpy as np
import torch
import pandas as pd
from rdkit import Chem
from tqdm import tqdm
from utils import mean_similarity

from rdkit import rdBase
import matplotlib.pyplot as plt

rdBase.DisableLog('rdApp.warning')
rdBase.DisableLog('rdApp.error')


class Trainer:
    def __init__(self, model: str, smiles_vae, gene_vae,
                 smile_vae_optimizer, gene_vae_optimizer: torch.optim.Optimizer, device):
        self.model = model
        self.smiles_vae = smiles_vae
        self.gene_vae = gene_vae
        self.smile_vae_optimizer = smile_vae_optimizer
        self.gene_vae_optimizer = gene_vae_optimizer
        self.device = device

    # 预训练药物编码器—确保药物编码器能够正确编码药物,并且能够生成与训练数据相似的新药物
    # 药物编码器能把药物映射到一个正态分布中
    # 药物解码器能够根据从这个分布中采样的向量生成新的药物-和原始分子相似
    def pre_train_smiles_vae(
            self,
            train_smile_dataloader, valid_smile_dataloader, tokenizer,
            smiles_vae_pre_train_results,
            smiles_epochs, temperature, max_len,
            pre_train_valid_smiles_file, pre_train_final_smiles_file, saved_pre_smiles_vae, ):
        temperature = 1.0
        pre_train_file_dir = os.path.dirname(pre_train_valid_smiles_file)
        os.makedirs(pre_train_file_dir, exist_ok=True)

        saved_model_file_dir = os.path.dirname(saved_pre_smiles_vae)
        os.makedirs(saved_model_file_dir, exist_ok=True)

        with open(smiles_vae_pre_train_results + "_" + self.model + ".csv", 'a+') as wf:
            # wf.truncate(0)
            wf.write("================================================\n")
            wf.write(
                '{},{},{},{},{},{},{},{},{}\n'.format(
                    'Epoch',
                    'Joint_loss',
                    'Rec_loss',
                    'KLD_loss',
                    'Total',
                    'Valid(Valid_rate)',
                    'Unique(Unique_rate)',
                    'Novelty(Novel_rate)',
                    'Diversity',
                )
            )
        print('\n')
        print('Pre Training Information:')

        # alpha = 0.5
        # beta = 1.0
        # 按照循环进行
        for epoch in range(smiles_epochs):
            total_joint_loss = 0
            total_rec_loss = 0
            total_kld_loss = 0
            self.smiles_vae.train()
            # 读取SMILES字符串

            for _, smiles in tqdm(enumerate(train_smile_dataloader), total=len(train_smile_dataloader),
                                  desc='Epoch {:d} / {:d}'.format(epoch + 1, smiles_epochs)):
                # 字符串数据转换为tensor
                smiles = smiles.to(self.device)
                # 解码SMILES字符串
                # 前向传播,只传入SMILES字符串,得到解码后的SMILES字符串
                # 目的：模型根据[1,5,9...]编码得到[1,5,9...]
                _, decoded = self.smiles_vae(smiles, None, temperature)
                # print(smiles[0],smiles[0].size())
                #
                # print(decoded[0],decoded[0].size())
                # print(decoded[0].argmax(dim=-1))
                # input()
                # 动态调整损失项比例
                # alpha是重构损失和KL散度损失的比例
                # alpha=0.99,模型注重生成分子的质量
                # alpha=0.01,模型注重潜在空间符合正态分布
                # beta是KL散度的缩放系数
                #
                alphas = (torch.cat([torch.linspace(0.99, 0.5, int(smiles_epochs * 0.5)),
                                     0.5 * torch.ones(smiles_epochs - int(smiles_epochs * 0.5)), ]).double().to(
                    self.device))

                # joint_loss, rec_loss, kld_loss = self.smiles_vae.joint_loss(
                #     decoded, targets=smiles, alpha=alphas[epoch], beta=1.0)

                # 关键语句,计算分子重构损失和KL散度损失
                joint_loss, rec_loss, kld_loss = self.smiles_vae.joint_loss(
                    decoded, targets=smiles, alpha=alphas[epoch], beta=1.0)

                self.smile_vae_optimizer.zero_grad()
                joint_loss.backward()
                self.smile_vae_optimizer.step()

                total_joint_loss += joint_loss.item()
                total_rec_loss += rec_loss.item()
                total_kld_loss += kld_loss.item()

            # if epoch % 10 == 0:  # 每10个epoch调整一次
            #     # val_loss, val_metrics = evaluate_model(model, val_loader)
            #     if epoch < int(smiles_epochs * 0.6):  # 前30个epoch更注重正则化
            #         beta = min(1.5, beta + 0.1)  # 逐渐增加beta的值
            #         alpha = max(0.1, alpha - 0.1)  # 逐渐减少alpha的值
            #     else:  # 后20个epoch更注重重建质量
            #         alpha = min(0.9, alpha + 0.1)  # 逐渐增加alpha的值
            #         beta = max(0.5, beta - 0.1)

            mean_joint_loss = total_joint_loss / smiles.size(0)
            mean_rec_loss = total_rec_loss / (smiles.size(0))
            mean_kld_loss = total_kld_loss / (smiles.size(0))

            self.smiles_vae.eval()
            valid_smiles = []
            label_smiles = []
            total_num_data = len(valid_smile_dataloader.dataset)

            for _, smiles in enumerate(valid_smile_dataloader):

                smiles = smiles.to(self.device)
                # print(smiles)
                # 分子编码器把分子编码成潜在向量
                latent_smile, _, _ = self.smiles_vae.encode(smiles)
                # 由潜在向量生成分子字串
                dec_sampled_char = self.smiles_vae.generation(latent_smile, max_len, tokenizer)
                # print(dec_sampled_char)
                output_smiles = ["".join(tokenizer.decode(
                    dec_sampled_char[i].squeeze().detach().cpu().numpy())).strip("^$ ").split("$")[0]
                                 for i in range(dec_sampled_char.size(0))]
                for i in range(len(output_smiles)):
                    mol = Chem.MolFromSmiles(output_smiles[i])
                    if (mol is not None
                            and mol.GetNumAtoms() > 1
                            and Chem.MolToSmiles(mol) != ' '):
                        valid_smiles.extend([output_smiles[i]])
                        label_smiles.extend(
                            ["".join(tokenizer.decode(
                                smiles[i].squeeze().detach().cpu().numpy())).strip("^$ ")])

            unique_smiles = list(set(valid_smiles))
            novel_smiles = [smi for smi in unique_smiles if smi not in label_smiles]

            pd.DataFrame(valid_smiles).to_csv(pre_train_valid_smiles_file + "_" + self.model + ".csv", index=False)

            valid_num = len(valid_smiles)
            valid_rate = 100 * len(valid_smiles) / total_num_data
            unique_num = len(unique_smiles)
            novel_num = len(novel_smiles)

            if valid_num != 0:
                unique_rate = 100 * unique_num / valid_num
                diversity = mean_similarity(valid_smiles, label_smiles)
            else:
                unique_rate = 100 * unique_num / (valid_num + 1)
                diversity = 1

            if unique_num != 0:
                novel_rate = 100 * novel_num / unique_num
            else:
                novel_rate = 100 * novel_num / (unique_num + 1)

            print(
                f'Epoch: {epoch + 1:d} / {smiles_epochs:d}, joint_loss: {mean_joint_loss:.3f}, rec_loss: {mean_rec_loss:.3f}, kld_loss: {mean_kld_loss:.3f}, Total: {total_num_data:d}, valid: {valid_num:d} ({valid_rate:.2f}), unique: {unique_num:d} ({unique_rate:.2f}), novel: {novel_num:d} ({novel_rate:.2f}), diversity: {diversity:.3f}'
            )

            with open(smiles_vae_pre_train_results + "_" + self.model + ".csv", 'a+') as wf:
                wf.write(
                    f'{epoch + 1},{mean_joint_loss:.3f},{mean_rec_loss:.3f},{mean_kld_loss:.3f},{total_num_data},{valid_num}({valid_rate:.2f}),{unique_num}({unique_rate:.2f}),{novel_num}({novel_rate:.2f}),{diversity:.3f}\n'
                )
            final_smiles = {'predict': valid_smiles, 'label': label_smiles}
            final_smiles = pd.DataFrame(final_smiles)

            final_smiles.to_csv(pre_train_final_smiles_file + "_" + self.model + ".csv", index=False)

        print('=' * 50)
        self.smiles_vae.save_model(saved_pre_smiles_vae + "_" + self.model + ".pkl")
        print(f'Pre-Trained SmilesVAE is saved in {saved_pre_smiles_vae + "_" + self.model + ".pkl"}')

        return self.smiles_vae

    def train(self, train_smile_dataloader, valid_smile_dataloader, tokenizer,
              train_epochs, temperature,
              latent_size, emb_size, max_len,
              valid_smiles_file, smiles_vae_train_results,
              saved_smiles_vae, saved_gene_vae, cell_name):

        self.gene_vae.train()
        self.smiles_vae.train()
        temperature = 1
        saved_model_file_dir = os.path.dirname(saved_smiles_vae)
        os.makedirs(saved_model_file_dir, exist_ok=True)
        train_result_file_dir = os.path.dirname(smiles_vae_train_results)
        os.makedirs(train_result_file_dir, exist_ok=True)
        with open(smiles_vae_train_results + "_" + self.model + ".csv", 'a+') as wf:
            # wf.truncate(0)
            wf.write("================================================\n")
            wf.write(
                '{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n'.format(
                    'Epoch',
                    'gene_joint_loss',
                    'gene_rec_loss',
                    'gene_kld_loss',
                    'pert_gene_joint_loss',
                    'pert_gene_rec_loss',
                    'pert_gene_kld_loss',
                    'smile_joint_loss',
                    'smile_rec_loss',
                    'smile_kld_loss',
                    'Total',
                    'Valid_num(Valid_rate)',
                    'Unique_num(Unique_rate)',
                    'Novelty_num(Novel_rate)',
                    'Diversity',
                )
            )
        print('\n')
        print('Training Information:')

        with open('datasets/LINCS/MCF7/landmark_dict.json', 'r') as f:
            files = json.load(f)
        # with open('datasets/LINCS/landmark_dict.json', 'r') as f:
        #     files = json.load(f)
        dfs = {}
        for cell_type, file_path in files.items():
            dfs[cell_type] = pd.read_csv(file_path, sep=',').iloc[:, 1:].values

        def row_wise_scale(df):
            row_mins = df.min(axis=1)
            row_maxs = df.max(axis=1)
            scaled_df = (df - row_mins[:, np.newaxis]) / (row_maxs[:, np.newaxis] - row_mins[:, np.newaxis])
            return scaled_df

        # 应用标准化
        for cell_type, df in dfs.items():
            # dfs[cell_type] = row_wise_scale(df)
            dfs[cell_type] = df

        gene_label = {}
        for i, j in files.items():
            gene_label[i] = dfs[i].mean(axis=0)
        aaa = 0

        for epoch in range(train_epochs):
            total_gene_joint_loss = 0
            total_gene_rec_loss = 0
            total_gene_kld_loss = 0

            total_pert_gene_joint_loss = 0
            total_pert_gene_rec_loss = 0
            total_pert_gene_kld_loss = 0
            total_smile_joint_loss = 0
            total_smile_rec_loss = 0
            total_smile_kld_loss = 0
            count = 0
            self.smiles_vae.train()

            # Operate on a batch of data
            l1 = []
            l2 = []
            l3 = []
            # l = []
            for _, (smiles, genes, cell) in tqdm(enumerate(train_smile_dataloader), total=len(train_smile_dataloader),
                                                 desc='Epoch {:d} / {:d}'.format(epoch + 1, train_epochs)):

                smiles, genes = smiles.to(self.device), genes.to(self.device)
                # self.smiles_vae.eval()
                ctr_genes = torch.zeros((genes.shape[0], genes.shape[1]), dtype=torch.float32).to(self.device)

                # 除2是修改后的
                for i, label in enumerate(cell):  # 假设cell是一个包含细胞类型的列表，如["MCF7", "A549", "HT29"]
                    ctr_genes[i] = torch.tensor(gene_label[label], dtype=torch.float32).to(self.device)



                # 1.从预训练的Smiles编码器中得到采样向量
                smile_latent_vectors, smiles_mu, smiles_logvar = self.smiles_vae.encode(smiles)
               #  print("药物",smile_latent_vectors[0])

                # 2.训练geneVAE，传入潜在向量，得到用于重构的采样向量 和 用于 条件的采样向量

                # 扰动的基因潜在向量，均值为0，方差为1
                # 得到扰动基因潜在向量，解码出潜在向量
                pert_gene_latent_vectors = self.gene_vae.encode(genes)
                # l.append(pert_gene_latent_vectors[0])



                decoded_gene_pert = self.gene_vae.decode(pert_gene_latent_vectors)

                # 基因潜在的向量，均值为0，方差为2
                gene_latent_vectors = self.gene_vae.encode(genes, smiles_mu, smiles_logvar)

                decoded_gene = self.gene_vae.decode(gene_latent_vectors)

                # 3.训练smilesVAE的解码器，传入采样向量 和 条件

                decoded = self.smiles_vae.decode(smiles, smile_latent_vectors, pert_gene_latent_vectors, temperature)

                alphas = (torch.cat([torch.linspace(0.99, 0.5, int(train_epochs*0.5)),
                                     0.5 * torch.ones(train_epochs - int(train_epochs*0.5)), ]).double().to(
                    self.device))

                smile_joint_loss, smile_rec_loss, smile_kld_loss = (
                    self.smiles_vae.joint_loss(decoded, targets=smiles, alpha=0.99, beta=1.0))

                # gene_joint_loss, gene_rec_loss, gene_kld_loss = self.gene_vae.joint_loss(
                #     decoded_gene, targets=ctr_genes, isCtl=1, alpha=alphas[epoch], beta=1.0)
                #
                # pert_gene_joint_loss, pert_gene_rec_loss, pert_gene_kld_loss = self.gene_vae.joint_loss(
                #     decoded_gene_pert, targets=genes, isCtl=0, alpha=alphas[epoch], beta=1.0)

                gene_joint_loss, gene_rec_loss, gene_kld_loss = self.gene_vae.joint_loss(
                   decoded_gene, targets=ctr_genes, isCtl=1, alpha=alphas[epoch], beta=1.0)

                pert_gene_joint_loss, pert_gene_rec_loss, pert_gene_kld_loss = self.gene_vae.joint_loss(
                    decoded_gene_pert, targets=genes, isCtl=0, alpha=alphas[epoch], beta=1.0)

                # loss = smile_rec_loss + gene_joint_loss + pert_gene_joint_loss

                loss = gene_joint_loss + pert_gene_joint_loss + smile_rec_loss
                l1.append(smile_rec_loss.item())
                l2.append(gene_joint_loss.item())
                l3.append(pert_gene_joint_loss.item())

                self.smile_vae_optimizer.zero_grad()
                self.gene_vae_optimizer.zero_grad()

                loss.backward()

                self.smile_vae_optimizer.step()
                self.gene_vae_optimizer.step()

                total_gene_joint_loss += gene_joint_loss.item()
                total_gene_rec_loss += gene_rec_loss.item()
                total_gene_kld_loss += gene_kld_loss.item()

                total_smile_joint_loss += smile_joint_loss.item()
                total_smile_rec_loss += smile_rec_loss.item()
                total_smile_kld_loss += smile_kld_loss.item()

                total_pert_gene_joint_loss += pert_gene_joint_loss.item()
                total_pert_gene_rec_loss += pert_gene_rec_loss.item()
                total_pert_gene_kld_loss += pert_gene_kld_loss.item()

                # 师兄新增
                count += 1
            # print(l)
            # stacked_tensor = torch.stack(l)
            # tensors_cpu = [tensor.detach().cpu().numpy() for tensor in stacked_tensor]

            # 打开一个文本文件以写入
            # with open(f'tensors{epoch}.csv', 'w') as f:
            #     # 遍历每个 NumPy 数组（即每个 tensor）
            #     for array in tensors_cpu:
            #         # 将数组转换为字符串，每个元素之间用空格分隔
            #         line = ','.join(map(str, array))
            #         # 写入文件，并在末尾添加换行符
            #         f.write(line + '\n')

            # plt.figure(figsize=(10, 6))
            # epochs = range(1, len(l1) + 1)
            # fig, axs = plt.subplots(1, 3, figsize=(18, 6))  # 1行3列，图形总大小为18x6英寸
            #
            # # 绘制Model 1的loss曲线
            # axs[0].plot(epochs, l1, label='Model 1 Loss', marker='o')
            # axs[0].set_title('smile_rec_loss Loss Curve')
            # axs[0].set_xlabel('Epochs')
            # axs[0].set_ylabel('Loss')
            # axs[0].legend()
            # axs[0].grid(True)
            #
            # # 绘制Model 2的loss曲线
            # axs[1].plot(epochs, l2, label='Model 2 Loss', marker='x')
            # axs[1].set_title('gene_joint_loss Loss Curve')
            # axs[1].set_xlabel('Epochs')
            # # 由于多个子图共享x轴标签，可以省略后续子图的x轴标签或设置为None以避免重复
            # axs[1].set_ylabel('Loss')
            # axs[1].legend()
            # axs[1].grid(True)
            #
            # # 绘制Model 3的loss曲线
            # axs[2].plot(epochs, l3, label='Model 3 Loss', marker='+')
            # axs[2].set_title('pert_gene_joint_loss Loss Curve')
            # # 同理，可以省略x轴标签
            # axs[2].set_ylabel('Loss')
            # axs[2].legend()
            # axs[2].grid(True)
            #
            # # 调整子图之间的间距（可选）
            # plt.tight_layout()
            # plt.savefig(f'D:/OneDrive/Desktop/SmilesGEN_/results/loss/loss{aaa}.png', dpi=300)
            # # 显示图形
            # # plt.show()
            # plt.close()

            aaa = aaa + 1
            mean_gene_joint_loss = total_gene_joint_loss / genes.size(0)
            mean_gene_rec_loss = total_gene_rec_loss / (genes.size(0) * 978)
            mean_gene_kld_loss = total_gene_kld_loss / (genes.size(0) * 64)

            mean_pert_gene_joint_loss = total_pert_gene_joint_loss / genes.size(0)
            mean_pert_gene_rec_loss = total_pert_gene_rec_loss / (genes.size(0) * 978)
            mean_pert_gene_kld_loss = total_pert_gene_kld_loss / (genes.size(0) * 64)

            # 师兄新增========================

            # mean_gene_joint_loss = total_gene_joint_loss / count
            # mean_gene_rec_loss = total_gene_rec_loss / count
            # mean_gene_kld_loss = total_gene_kld_loss / count
            #
            # mean_pert_gene_joint_loss = total_pert_gene_joint_loss / count
            # mean_pert_gene_rec_loss = total_pert_gene_rec_loss / count
            # mean_pert_gene_kld_loss = total_pert_gene_kld_loss / count

            # ===================

            mean_smile_joint_loss = total_smile_joint_loss / smiles.size(0)
            mean_smile_rec_loss = total_smile_rec_loss / (smiles.size(0))
            mean_smile_kld_loss = total_smile_kld_loss / (smiles.size(0))

            self.gene_vae.eval()
            self.smiles_vae.eval()

            valid_smiles = []
            label_smiles = []
            total_num_data = len(valid_smile_dataloader.dataset)

            for _, (smiles, genes, _) in enumerate(valid_smile_dataloader):

                smiles, genes = smiles.to(self.device), genes.to(self.device)

                gene_info = self.gene_vae.encode(genes)

                if self.model == 'RNN':
                    rand_smile_latent = torch.randn(genes.size(0), latent_size).to(self.device)
                else:
                    rand_smile_latent = torch.randn(genes.size(0), emb_size).to(self.device)

                dec_sampled_char = self.smiles_vae.generation(rand_smile_latent, max_len, tokenizer,
                                                              gene_info)
                output_smiles = ["".join(tokenizer.decode(
                    dec_sampled_char[i].squeeze().detach().cpu().numpy())).strip("^$ ").split("$")[0]
                                 for i in range(dec_sampled_char.size(0))]

                for i in range(len(output_smiles)):
                    mol = Chem.MolFromSmiles(output_smiles[i])
                    if (mol is not None
                            and mol.GetNumAtoms() > 1
                            and Chem.MolToSmiles(mol) != ' '):
                        valid_smiles.extend([output_smiles[i]])
                        label_smiles.extend(["".join(tokenizer.decode(
                            smiles[i].squeeze().detach().cpu().numpy())).strip("^$ ")])
            unique_smiles = list(set(valid_smiles))
            novel_smiles = [smi for smi in unique_smiles if smi not in label_smiles]
            pd.DataFrame(valid_smiles).to_csv(valid_smiles_file + "_" + self.model + ".csv", index=False)

            valid_num = len(valid_smiles)
            valid_rate = 100 * len(valid_smiles) / total_num_data
            unique_num = len(unique_smiles)
            novel_num = len(novel_smiles)

            if valid_num != 0:
                unique_rate = 100 * unique_num / valid_num
                diversity = mean_similarity(valid_smiles, label_smiles)
            else:
                unique_rate = 100 * unique_num / (valid_num + 1)
                diversity = 1

            if unique_num != 0:
                novel_rate = 100 * novel_num / unique_num
            else:
                novel_rate = 100 * novel_num / (unique_num + 1)

            print(
                f'Epoch: {epoch + 1:d} / {train_epochs:d}, gene_joint_loss: {mean_gene_joint_loss:.3f}, gene_rec_loss: {mean_gene_rec_loss:.3f},  gene_kld_loss: {mean_gene_kld_loss:.3f},pert_gene_joint_loss: {mean_pert_gene_joint_loss:.3f}, pert_gene_rec_loss: {mean_pert_gene_rec_loss:.3f},pert_gene_kld_loss: {mean_pert_gene_kld_loss:.3f}, smile_joint_loss: {mean_smile_joint_loss:.3f}, smile_rec_loss: {mean_smile_rec_loss:.3f}, smile_kld_loss: {mean_smile_kld_loss:.3f}, Total: {total_num_data:d}, valid: {valid_num:d} ({valid_rate:.2f}), unique: {unique_num:d} ({unique_rate:.2f}), novel: {novel_num:d} ({novel_rate:.2f}), diversity: {diversity:.3f}'
            )

            # Save trained results to file
            with open(smiles_vae_train_results + "_" + self.model + ".csv", 'a+') as wf:
                wf.write(
                    f'{epoch + 1},{mean_gene_joint_loss:.3f},{mean_gene_rec_loss:.3f},{mean_gene_kld_loss:.3f}, {mean_pert_gene_joint_loss:.3f} ,{mean_pert_gene_rec_loss:.3f},{mean_pert_gene_kld_loss:.3f}, {mean_smile_joint_loss:.3f},{mean_smile_rec_loss:.3f},{mean_smile_kld_loss:.3f},{total_num_data},{valid_num}({valid_rate:.2f}),{unique_num}({unique_rate:.2f}),{novel_num}({novel_rate:.2f}),{diversity:.3f}\n'
                )
            final_smiles = {'predict': valid_smiles, 'label': label_smiles}
            final_smiles = pd.DataFrame(final_smiles)
            final_smiles.to_csv(valid_smiles_file + "_" + self.model + ".csv", index=False)
        print('=' * 50)
        self.smiles_vae.save_model(saved_smiles_vae + "_" + self.model + ".pkl")
        print(f'Trained SmilesVAE is saved in {saved_smiles_vae + "_" + self.model + ".pkl"}')

        self.gene_vae.save_model(saved_gene_vae + '_' + cell_name + "_" + self.model + '.pkl')
        print('Trained GeneVAE is saved in {}'.format(saved_gene_vae + '_' + cell_name + "_" + self.model + '.pkl'))

        return self.smiles_vae
