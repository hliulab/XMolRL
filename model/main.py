import torch
import torch.nn as nn
from trainer import Trainer
import torch.nn.functional as F
from utils import *
from tokenizer import vocabulary
from dataset import load_smiles_data, load_test_gene_data, pre_load_smiles_data
from model import create_smiles_model, create_optimizer, GeneVAE
from generation import generation
from likelihood import likelihood
from evaluation import evaluation
import argparse
import os
from rdkit import Chem, rdBase
from rdkit.Chem import QED
import time
import csv
import pandas as pd
from itertools import chain

if __name__ == '__main__':
    # file_name

    i = "mcf7_quanbu_10_50"
    # i = "mcf7_200_2000"
    # 参数获取
    protein_list = ["AKT1", "AKT2", "AURKB", "CTSK",
                    "EGFR", "HDAC1", "MTOR", "PIK3CA",
                    "SMAD3", "TP53",
                    "TNBC", "RC", "LUAD",
                    "A1NYA", "A1NYB", "A1QB",
                    "A2NYA", "A2NYB", "A2QB"]
    a = protein_list[0]
    # smile,gene,smile

    lr_lst = [5e-4, 1e-5, 1e-4]
    # smile,SmileGen
    epoch_lst = [100, 200]

    # 训练 python main.py --pre_train_smiles_vae --train --result_file 1_MCF7 --protein_name AKT1 --cell_name MCF7 --smiles_epochs 100 --train_epochs 200
    # 训练时需要有文本改动介绍

    parser = argparse.ArgumentParser(description='SmilesGEN parse')

    parser.add_argument("--result_file", type=str, default="123",
                        help="Result file name")

    file_path = os.path.join("results/MCF7/", str(i))
    parser.add_argument("--use_seed", action="store_true",
                        help="Apply seed for reproduce experimental results")
    parser.add_argument("--use_all", action="store_true",
                        help="Apply seed for reproduce experimental results")
    parser.add_argument("--cell_name", type=str, default="MCF7",
                        help="Cell name of LINCS files, e.g., mcf7")
    parser.add_argument("--protein_name", type=str, default=f"{a}",
                        help="10 proteins are AKT1, AKT2, AURKB, CTSK, EGFR, HDAC1, MTOR, PIK3CA, SMAD3, and TP53")
    parser.add_argument("--model", type=str, default="RNN",
                        help="Model type, e.g., RNN, Transformer, GRU, LSTM")
    parser.add_argument("--smiles_dropout", type=float, default=0.1,
                        help="Dropout rate for SmilesGEN")
    # ============================================
    # pre-train parameters
    parser.add_argument("--pre_train_smiles_vae", action="store_true",
                        help="Pre-train SmilesVAE")
    parser.add_argument("--test_smiles_vae", action="store_true",
                        help="Test SmilesVAE")
    parser.add_argument("--smiles_epochs", type=int, default=epoch_lst[0],
                        help="Number of training epochs for SmilesVAE")
    parser.add_argument("--emb_size", type=int, default=128,
                        help="Embedding size for SmilesVAE")
    parser.add_argument("--hidden_size", type=int, default=256,
                        help="Hidden layer size for SmilesVAE")  # 192
    parser.add_argument("--num_layers", type=int, default=3,
                        help="Number of training layers for SmilesVAE")
    parser.add_argument('--latent_size', type=int, default=64,
                        help='Latent vector dimension of SmilesVAE', )
    parser.add_argument("--pre_train_smiles_lr", type=float, default=lr_lst[0],
                        help="Learning rate for Pre-Train SmilesVAE")
    parser.add_argument('--bidirectional', type=bool, default='True',
                        help='Apply bidirectional RNN')
    parser.add_argument('--temperature', type=float, default=1,
                        help='Temperature of the SMILES VAE')
    parser.add_argument('--train_rate', type=float, default=0.9,
                        help='Split training and validating subsets by training rate')
    parser.add_argument('--max_len', type=int, default=100,
                        help='Maximum length of SMILES strings')
    parser.add_argument('--saved_pre_smiles_vae', type=str, default=f'{file_path}/saved_model/saved_pre_smiles_vae',
                        help='Save the pre-trained SmilesVAE')
    parser.add_argument('--pre_train_valid_smiles_file', type=str,
                        default=f'{file_path}/pre_train/pre_train_predicted_valid_smiles',
                        help='Save the valid SMILES into file', )
    parser.add_argument('--pre_train_final_smiles_file', type=str,
                        default=f'{file_path}/pre_train/pre_train_final_smiles',
                        help='Save the valid SMILES into file', )
    parser.add_argument('--smiles_vae_pre_train_results', type=str,
                        default=f'{file_path}/pre_train/smiles_vae_pre_train_results',
                        help='Path to save the results of pre-trained SmilesVAE')
    parser.add_argument('--variant', action='store_true',
                        help='Apply variant smiles')
    # ===========================
    # train SmilesGEN
    parser.add_argument('--train', action='store_true',
                        help='Train GeneVAE')
    parser.add_argument('--test_gene_vae', action='store_true',
                        help='Validate GeneVAE')
    parser.add_argument('--generation', action='store_true',
                        help='Validate GeneVAE')
    parser.add_argument('--train_epochs', type=int, default=epoch_lst[1],
                        help='GeneVAE training epochs')
    parser.add_argument('--gene_num', type=int, default=978,
                        help='Number of gene values')
    parser.add_argument('--gene_hidden_sizes', type=int, default=[512, 256, 128],
                        help='Hidden layer sizes of GeneVAE')  # MCF7: [512, 256, 128, 100] 192
    parser.add_argument('--gene_lr', type=float, default=lr_lst[2],
                        help='Learning rate of GeneVAE')  # MCF7: 1e-4
    parser.add_argument('--gene_batch_size', type=int, default=64,
                        help='Batch size for training GeneVAE')  # 64
    parser.add_argument('--gene_dropout', type=float, default=0.2,
                        help='Dropout probability')
    parser.add_argument('--gene_expression_file_path', type=str, default='datasets/LINCS/MCF7/',
                        help='Path of the training gene expression profile dataset for the VAE')
    parser.add_argument('--test_gene_data', type=str, default='datasets/test_protein/',
                        help='Path of the gene expression profile dataset for test proteins or test disease')
    parser.add_argument('--saved_gene_vae', type=str, default=f'{file_path}/saved_model/saved_gene_vae',
                        help='Save the trained GeneVAE')
    parser.add_argument('--gene_vae_train_results', type=str,
                        default=f'{file_path}/train_results/gene_vae_train_results.csv',
                        help='Path to save the results of trained GeneVAE')
    parser.add_argument('--one_gene_density_figure', type=str,
                        default=f'{file_path}/evaluate/one_gene_density_figure.pdf',
                        help='Path to save the density figures of gene data')
    parser.add_argument('--all_gene_density_figure', type=str,
                        default=f'{file_path}/evaluate/all_gene_density_figure.pdf',
                        help='Path to save the density figures of gene data')
    parser.add_argument('--smiles_lr', type=float, default=lr_lst[1],
                        help='Learning rate of Train SmilesVAE')
    parser.add_argument('--smiles_vae_train_results', type=str,
                        default=f'{file_path}/train_results/smiles_vae_train_results',
                        help='Path to save the results of trained SmilesVAE')
    parser.add_argument('--valid_smiles_file', type=str, default=f'{file_path}/train_results/predicted_valid_smiles',
                        help='Save the valid SMILES into file')
    parser.add_argument('--final_smiles_file', type=str, default=f'{file_path}/train_results/final_smiles',
                        help='Save the valid SMILES into file')
    parser.add_argument('--saved_smiles_vae', type=str, default=f'{file_path}/saved_model/saved_smiles_vae',
                        help='Save the trained SmilesVAE', )

    # ===========================
    # Molecule selection with similar ligands
    parser.add_argument('--calculate_tanimoto', action='store_true',
                        help='Calculate tanimoto similarity for the source ligand and generated SMILES')
    # Add --calculate_tanimoto to calculate Tanimoto similarity
    parser.add_argument('--candidate_num', type=int, default=128,
                        help='Number of candidate SMILES strings')
    parser.add_argument('--gene_type', type=str, default='gene_symbol',
                        help='Gene types')
    parser.add_argument('--source_path', type=str, default='datasets/ligands/source_',
                        help='Load the source SMILES strings of known ligands')
    parser.add_argument('--gen_path', type=str, default=f'{file_path}/generation/',
                        help='Save the generated SMILES strings')

    parser.add_argument('--mol_figure_path', type=str, default=f'{file_path}/evaluate/mol_img/',
                        help='Save the image of model')

    # reinforcement learning
    parser.add_argument('--reinforcement_learning', action='store_true', help='start reinforcement learning')
    parser.add_argument('--calculate_ledock', action='store_true', help='ledock')
    args = parser.parse_args()

    if args.use_seed:
        rng = set_seed(42)
    tokenizer = vocabulary(args)
    tokenizer.build_vocab()
    experience = Inception(tokenizer)

    # 预训练的药物数据,0.9比率
    pre_train_dataLoder, pre_valid_dataLoder = pre_load_smiles_data(
        tokenizer,
        args.gene_expression_file_path, args.cell_name,
        args.gene_num, args.gene_batch_size,
        0.9, args.variant)

    # 训练阶段药物和表达谱一一对应的数据集,0.8比率
    train_dataLoder, valid_dataLoder = load_smiles_data(
        tokenizer,
        args.gene_expression_file_path, args.cell_name,
        args.gene_num, args.gene_batch_size,
        0.8, args.variant)

    device = get_device()

    smiles_vae = create_smiles_model(
        args.model, args.emb_size,
        args.hidden_size, args.num_layers,
        args.latent_size, args.bidirectional,
        tokenizer, device, dropout=args.smiles_dropout)

    gene_vae = GeneVAE(
        args.gene_num, args.gene_hidden_sizes,
        args.latent_size, args.gene_num,
        nn.ReLU(), args.gene_dropout).to(device)

    agent_smiles = create_smiles_model(
        args.model, args.emb_size,
        args.hidden_size, args.num_layers,
        args.latent_size, args.bidirectional,
        tokenizer, device, dropout=args.smiles_dropout)

    agent_gene = GeneVAE(
        args.gene_num, args.gene_hidden_sizes,
        args.latent_size, args.gene_num,
        nn.ReLU(), args.gene_dropout).to(device)
    # ========================================================= #
    #                1. 预训练 SmilesVAE                         #
    # ========================================================= #
    if args.pre_train_smiles_vae:
        show_smiles_vae_hyperparamaters(args)
        print("Pre train SmilesVAE...")
        smile_vae_optimizer = create_optimizer(smiles_vae, args.pre_train_smiles_lr)
        trainer = Trainer(
            args.model, smiles_vae, gene_vae, smile_vae_optimizer, None, device)
        # Pre-Train SmilesVAE
        # 预训练,传入参数:训练和验证,词汇处理器,结果,轮次,温度,最大长度,预训练valid文件,预训练final文件,保存预训练模型
        trainer.pre_train_smiles_vae(
            pre_train_dataLoder, pre_valid_dataLoder, tokenizer,
            args.smiles_vae_pre_train_results,
            args.smiles_epochs, args.temperature, args.max_len,
            args.pre_train_valid_smiles_file, args.pre_train_final_smiles_file, args.saved_pre_smiles_vae)
    # ========================================================= #
    #                2. 训练整个模型                              #
    # ========================================================= #
    if args.train:
        show_smiles_vae_hyperparamaters(args)
        show_gene_vae_hyperparamaters(args)

        print("训练整个模型...")
        # 创建优化器
        smile_vae_optimizer = create_optimizer(smiles_vae, args.smiles_lr)
        encoder_params = list(smiles_vae.encoder.parameters())
        decoder_params = list(smiles_vae.decoder.parameters())
        for param in encoder_params:
            param.requires_grad = False

        # for param in decoder_params:
        #     param.requires_grad = False

        # smile_vae_optimizer = torch.optim.Adam(decoder_params, lr=args.smiles_lr)
        gene_vae_optimizer = create_optimizer(gene_vae, args.gene_lr)

        # 加载预训练的SmilesVAE
        smiles_vae.load_model(args.saved_pre_smiles_vae + "_" + args.model + ".pkl")

        trainer = Trainer(args.model,
                          smiles_vae, gene_vae,
                          smile_vae_optimizer, gene_vae_optimizer, device)
        trainer.train(
            train_dataLoder, valid_dataLoder,
            tokenizer, args.train_epochs, args.temperature,
            args.latent_size, args.emb_size,
            args.max_len,
            args.valid_smiles_file, args.smiles_vae_train_results,
            args.saved_smiles_vae, args.saved_gene_vae, args.cell_name)
    # ========================================================= #
    #                3. Generation                              #
    # ========================================================= #
    if os.path.exists(args.saved_gene_vae + '_' + args.cell_name + '_' + args.model + '.pkl'):
        print("GeneVAE训练完毕,验证基因表达谱分布...")
        # gene_vae.load_model('results/saved_gene_vae_mcf7_RNN.pkl')
        # gene_vae.load_model(args.saved_gene_vae + '_' + args.cell_name + "_" + args.model + '.pkl')
        # gene_vae.load_model(r"D:\OneDrive\Desktop\SmilesGEN项目\SmilesGEN_1\results\AKT1\7\saved_model\saved_gene_vae_MCF7_RNN.pkl")
        # show_all_gene_densities(args, gene_vae)
        print('Gene expression profile distribution is created.')
    if args.use_all:
        smiles_vae.load_model(args.saved_smiles_vae + "_" + args.model + ".pkl")
        gene_vae.load_model(args.saved_gene_vae + '_' + args.cell_name + "_" + args.model + '.pkl')
        smiles_vae.eval()
        gene_vae.eval()
        for i in ["AKT1", "AKT2", "AURKB", "CTSK", "EGFR", "HDAC1", "MTOR", "PIK3CA", "SMAD3", "TP53"]:

            args.protein_name = i
            if args.generation:
                print("开始由基因表达谱生成SMILES分子...")

                test_gene_loader = load_test_gene_data(
                    args.test_gene_data, args.cell_name, args.protein_name, args.gene_type, args.gene_batch_size)

                generation(args.model,
                           smiles_vae, gene_vae,
                           test_gene_loader, args.latent_size, args.candidate_num,
                           args.max_len, args.gen_path, args.protein_name,
                           tokenizer, device)
            # ========================================================= #
            #                4. Tanimoto                                #
            # ========================================================= #
            if args.calculate_tanimoto:
                print("评估生成的类药物分子与已知靶蛋白的配体药物的Tanimoto相似度.")
                evaluation(
                    args.model,
                    args.gene_expression_file_path, args.cell_name,
                    args.gene_num,
                    args.source_path, args.protein_name,
                    args.gen_path, args.candidate_num,
                    args.mol_figure_path)

    if not args.use_all:
        if args.generation:
            print("开始由基因表达谱生成SMILES分子...")
            smiles_vae.load_model(args.saved_smiles_vae + "_" + args.model + ".pkl")
            gene_vae.load_model(args.saved_gene_vae + '_' + args.cell_name + "_" + args.model + '.pkl')
            smiles_vae.eval()
            gene_vae.eval()
            test_gene_loader = load_test_gene_data(
                args.test_gene_data, args.cell_name, args.protein_name, args.gene_type, args.gene_batch_size)

            generation(args.model,
                       smiles_vae, gene_vae,
                       test_gene_loader, args.latent_size, args.candidate_num,
                       args.max_len, args.gen_path, args.protein_name,
                       tokenizer, device)
        # ========================================================= #
        #                4. Tanimoto                                #
        # ========================================================= #
        if args.calculate_tanimoto:
            print("评估生成的类药物分子与已知靶蛋白的配体药物的Tanimoto相似度.")
            evaluation(
                args.model,
                args.gene_expression_file_path, args.cell_name,
                args.gene_num,
                args.source_path, args.protein_name,
                args.gen_path, args.candidate_num,
                args.mol_figure_path)


    # test_all = 1
    # if test_all:
    #     for i in []:

    # ======================================================================= #
    #                5. reinforcement_learning                                #
    # ======================================================================= #

    def scoring_function(smiles, dock_file_dir, k=-10, num_processes=128):
        docking_score = get_ledock_score_parallel(smiles, n=num_processes, pool='process',
                                                  dock_file_dir='data/ledock', work_dir=dock_file_dir + '_',
                                                  save_work_dir=False)
        docking_score = [max(_score, k) / k for _score in docking_score]
        qed_score = [QED.qed(Chem.MolFromSmiles(smi)) if Chem.MolFromSmiles(smi) is not None else 0 for smi in smiles]
        score = [_dock if _qed >= 0.34 else 0 for _dock, _qed in zip(docking_score, qed_score)]
        # score = [((_dock ** 0.5) * (_qed ** 0.5))  if _qed >= 0.34 and _dock > 0 else 0 for _dock, _qed in zip(docking_score, qed_score)]
        return np.array(score, dtype=np.float32)


    def update_alpha_beta(epoch, max_epochs, alpha_start=1.0, beta_start=0.1):
        alpha = alpha_start * (1 - epoch / max_epochs)
        beta = beta_start * (epoch / max_epochs)
        return alpha, beta


    def adjust_gamma(unique_rate, gamma_start=0.1, threshold=0.9):
        if unique_rate < threshold:
            return gamma_start * 1.1  # 增加探索强度
        return gamma_start * 0.9  # 减少探索强度


    smiles_vae.load_model(args.saved_smiles_vae + "_" + args.model + ".pkl")
    gene_vae.load_model(args.saved_gene_vae + '_' + args.cell_name + "_" + args.model + '.pkl')
    # smiles_vae.eval()
    # gene_vae.eval()
    agent_smiles.load_model(args.saved_smiles_vae + "_" + args.model + ".pkl")
    agent_gene.load_model(args.saved_gene_vae + '_' + args.cell_name + "_" + args.model + '.pkl')

    if args.reinforcement_learning:
        print("开始由基因表达谱生成SMILES分子...")
        smiles_vae.load_model(args.saved_smiles_vae + "_" + args.model + ".pkl")
        gene_vae.load_model(args.saved_gene_vae + '_' + args.cell_name + "_" + args.model + '.pkl')
        smiles_vae.eval()
        gene_vae.eval()
        agent_smiles.load_model(args.saved_smiles_vae + "_" + args.model + ".pkl")
        agent_gene.load_model(args.saved_gene_vae + '_' + args.cell_name + "_" + args.model + '.pkl')
        # agent_smiles.eval()
        # agent_gene.eval()

        for param in smiles_vae.parameters():
            param.requires_grad = False

        for param in gene_vae.parameters():
            param.requires_grad = False

        for param in agent_smiles.encoder.parameters():
            param.requires_grad = False

        for param in agent_gene.decoder.parameters():
            param.requires_grad = False

        model_params = [agent_smiles.decoder.parameters(), agent_gene.encoder.parameters()]
        optimizer = torch.optim.Adam(
            chain(*model_params),
            lr=lr_lst[2]
        )

        test_gene_loader = load_test_gene_data(
            args.test_gene_data, args.cell_name, args.protein_name, args.gene_type, args.gene_batch_size)

        # prior_generate_smiles = generation(args.model,
        #                                    smiles_vae, gene_vae,
        #                                    test_gene_loader, args.latent_size, args.candidate_num,
        #                                    args.max_len, args.gen_path, args.protein_name,
        #                                    tokenizer, device)

        total_score = 0
        save_score = []
        save_loss = []
        start_time = time.time()
        for epoch in range(200):
            rand_z_for_use = torch.randn(args.candidate_num, args.latent_size).to(device)
            agent_tokens, agent_generate_smiles, log_probs, entropy = generation(
                args.model, agent_smiles, agent_gene, test_gene_loader, args.latent_size,
                args.candidate_num, args.max_len, args.gen_path, args.protein_name,
                tokenizer, rand_z_for_use, device
            )

            # unique_idxs = unique(agent_tokens)
            # agent_tokens = agent_tokens[unique_idxs]
            # agent_log_probs = log_probs[unique_idxs]
            agent_log_probs = log_probs
            # entropy = entropy[unique_idxs]
            # agent_generate_smiles = [agent_generate_smile for i, agent_generate_smile in
            #                          enumerate(agent_generate_smiles) if i in unique_idxs]

            prior_log_probs, prior_entropy = likelihood(
                smiles_vae, gene_vae, test_gene_loader, args.latent_size,
                agent_tokens.size(0), args.max_len, tokenizer, agent_tokens, rand_z_for_use, device
            )
            unique_smiles = list(set(agent_generate_smiles))
            unique_rate = 100 * len(unique_smiles) / len(agent_generate_smiles)
            # print(f"prior_log_probs:{prior_log_probs},prior_log_probs.mean:{prior_log_probs.mean()}")
            # agent_log_probs, agent_entropy = likelihood(
            #     agent_smiles, agent_gene, test_gene_loader, args.latent_size,
            #     agent_tokens.size(0), args.max_len, tokenizer, agent_tokens, rand_z_for_use, device
            # )

            # print(f"agent_log_probs:{agent_log_probs},agent_log_probs.mean:{agent_log_probs.mean()}")
            score = scoring_function(agent_generate_smiles, num_processes=128, dock_file_dir='data/ledock')
            score, scaffold, scaf_fp = experience.update_score(agent_generate_smiles, score)
            score = torch.tensor(score, requires_grad=True).to(device)
            mean_score = score.mean()
            # augmented_likelihood = prior_log_probs-50*score
            # print(f"prior_log_probs:{prior_log_probs} \n agent_log_probs:{agent_log_probs} \n score:{score}")

            # loss = log_probs*score
            # loss = loss.mean()
            # entropy_loss = -torch.mean(entropy)
            #
            # #loss = 20*torch.pow((1-mean_score),2)
            # total_loss = loss+0.01*entropy_loss
            score = 50 * score
            alpha, beta = update_alpha_beta(epoch, 200)
            gamma = adjust_gamma(unique_rate)
            # final_loss = torch.pow((augmented_likelihood - agent_log_probs), 2)
            final_loss = alpha * torch.mean(agent_log_probs * score) + beta * torch.mean(
                prior_log_probs) - gamma * entropy.mean()
            # kl_loss = F.kl_div(agent_log_probs, prior_log_probs, reduction='batchmean')
            # final_loss = (augmented_likelihood-agent_log_probs)+0.1*kl_loss
            # 经验池部分：建议不加
            # if len(experience) > 4:
            #     exp_seqs, exp_score, exp_prior_likelihood = experience.sample(4)
            #     exp_agent_likelihood, exp_entropy = likelihood(agent_smiles,agent_gene,test_gene_loader,args.latent_size,4,args.max_len,tokenizer,exp_seqs.long(),device)
            #     exp_augmented_likelihood = exp_prior_likelihood + 20 * exp_score
            #     exp_augmented_likelihood = torch.tensor(exp_augmented_likelihood).to(device)
            #     exp_loss = torch.pow((torch.tensor(exp_augmented_likelihood) - exp_agent_likelihood), 2)
            #     #exp_loss = torch.pow((torch.tensor(exp_augmented_likelihood) - exp_agent_likelihood), 2)
            #     # exp_loss = - exp_agent_likelihood * Variable(exp_score)
            #     final_loss = torch.cat((final_loss, exp_loss), 0)
            #     agent_log_probs = torch.cat((agent_log_probs, exp_agent_likelihood), 0)
            #
            #     # Then add new experience
            # agent_tokens = agent_tokens.tolist()
            # experience.add_experience(agent_generate_smiles,agent_tokens, score, prior_log_probs, scaffold, scaf_fp)

            # Calculate loss
            final_loss = final_loss.mean()

            # Add regularizer that penalizes high likelihood for the entire sequence
            # loss_p = - (1 / agent_likelihood).mean()
            # loss += 5 * 1e3 * loss_p

            # Calculate gradients and make an update to the network weights
            optimizer.zero_grad()
            final_loss.backward()
            optimizer.step()
            mean_train_loss = final_loss.detach().item()

            # Convert to numpy arrays so that we can print them
            # augmented_likelihood = augmented_likelihood.data.cpu().numpy()
            # agent_log_probs = agent_log_probs.data.cpu().numpy()
            # prior_log_probs = prior_log_probs.data.cpu().numpy()
            save_loss.append(final_loss.item())
            save_score.append(mean_score)
            # print(
            #     'Epoch: {:d} / {:d}, loss: {:.3f}, score: {:.3f}'.format( \
            #         epoch + 1,
            #         200,
            #         total_loss.item(),
            #         mean_score
            #     ))
            time_elapsed = (time.time() - start_time) / 3600
            time_left = (time_elapsed * ((200 - epoch) / (epoch + 1)))
            print(
                'Epoch: {:d} / {:d}, prior_log_probs:{:.3f},agent_log_probs:{:.3f},loss: {:.3f}, score: {:.3f}, Fraction valid SMILES: {:4.1f} ,'
                'Unique_rate: {:4.1f}, Time elapsed: {:.2f}h Time left: {:.2f}h'.format(
                    epoch + 1,
                    200,
                    prior_log_probs.mean().item(),
                    agent_log_probs.mean().item(),
                    final_loss.item(),
                    mean_score,
                    fraction_valid_smiles(agent_generate_smiles) * 100, unique_rate,
                    time_elapsed, time_left
                ))

        agent_smiles.save_model(args.saved_smiles_vae + "_" + args.protein_name + "_reinforcement.pkl")
        # print(f'Trained SmilesVAE is saved in {saved_smiles_vae + "_" + self.model + ".pkl"}')
        print("Trained SmilesVAE is saved")
        agent_gene.save_model(
            args.saved_gene_vae + '_' + args.cell_name + "_" + args.protein_name + "_reinforcement.pkl")
        # print('Trained GeneVAE is saved in {}'.format(saved_gene_vae + '_' + cell_name + "_" + self.model + '.pkl'))
        print("Trained GeneVAE is saved")
        mean_score = mean_score.item()
        filename = args.protein_name + "loss_score.csv"
        with open(filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['loss', 'score'])
            for l, s in zip(save_loss, save_score):
                writer.writerow([l, s])

    if args.calculate_tanimoto:
        print("评估生成的类药物分子与已知靶蛋白的配体药物的Tanimoto相似度.")
        evaluation(
            args.model,
            args.gene_expression_file_path, args.cell_name,
            args.gene_num,
            args.source_path, args.protein_name,
            args.gen_path, args.candidate_num,
            args.mol_figure_path)

    if args.calculate_ledock:
        print("计算生成药物的ledock分数")
        gen_path = args.gen_path + 'res-' + args.protein_name + "-" + args.model + "-withprior" + '.csv'
        gen_data = pd.read_csv(gen_path)
        gen_data = gen_data['SMILES'].tolist()
        scores = scoring_function(gen_data, dock_file_dir='data/ledock')
        print(scores)
        for smile, score in enumerate(zip(gen_data, scores)):
            print(smile)
            print(score)
            print('-----')