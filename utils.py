import os
import random
import torch
import numpy as np
import pandas as pd
import subprocess
import re
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import AllChem
import matplotlib.pyplot as plt
from rdkit.DataStructs import FingerprintSimilarity
from torch.utils.data import Dataset
from rdkit.Chem import Draw
from rdkit import DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect as Morgan
from matplotlib.image import imread
from rdkit import rdBase
import shutil
import linecache
from typing import Tuple, List
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, ALL_COMPLETED
from likelihood import likelihood
rdBase.DisableLog('rdApp.warning')


# ============================================================================
# GPU 选择
# get_gpu_memory：获取GPU内存信息,
# select_max_available_gpu：选择最大可用的GPU
# get_device：获取GPU设备
def get_gpu_memory():
    _output_to_list = lambda x: x.decode('ascii').split('\n')[:-1]  # noqa: E731
    COMMAND = "nvidia-smi --query-gpu=memory.free --format=csv"
    memory_free_info = _output_to_list(subprocess.check_output(COMMAND.split()))[1:]
    memory_free_values = [int(re.findall(r'\d+', info)[0]) for info in memory_free_info]
    return memory_free_values


def select_max_available_gpu():
    memory_free_values = get_gpu_memory()
    available_gpus = {i: memory for i, memory in enumerate(memory_free_values)}
    if not available_gpus:
        raise ValueError('No available GPU.')
    # available_gpus 排序
    available_gpus = sorted(available_gpus.items(), key=lambda x: x[1], reverse=True)
    return available_gpus[0][0]


def get_device():
    return torch.device(
        "cuda:" + str(select_max_available_gpu()) if torch.cuda.is_available() else "cpu"
    )


# ===========================================================================
# 设置随机种子
def set_seed(seed):
    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    return rng


# ===========================================================================
def kld_loss(mu, logvar: torch.Tensor,kld_weight=1.0):
    mu = mu.double()
    logvar = logvar.double()

    kld = -0.5 *kld_weight* torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    return kld


# ===========================================================================


def tanimoto_similarity(smi1, smi2):
    mols = [Chem.MolFromSmiles(smi1), Chem.MolFromSmiles(smi2)]
    fps = [AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024) for mol in mols]
    sim_score = FingerprintSimilarity(fps[0], fps[1])

    return sim_score


def mean_similarity(pred_smiles, label_smiles):
    all_scores = [
        tanimoto_similarity(pred, label) for pred, label in zip(pred_smiles, label_smiles)
    ]
    mean_score = np.mean(all_scores)

    return mean_score


# ==========================================================================
def show_gene_vae_hyperparamaters(args):
    # Hyper-parameters
    params = {}
    print('\n\nGeneVAE Hyperparameter Information:')
    print('=' * 50)
    params['GENE_EXPRESSION_FILE'] = args.gene_expression_file_path
    params['CELL_NAME'] = args.cell_name
    params['GENE_EPOCHS'] = args.train_epochs
    params['GENE_LR'] = args.gene_lr
    params['GENE_NUM'] = args.gene_num
    params['GENE_HIDDEN_SIZES'] = args.gene_hidden_sizes
    params['GENE_LATENT_SIZE'] = args.latent_size
    params['GENE_BATCH_SIZE'] = args.gene_batch_size
    params['GENE_DROUPOUT'] = args.gene_dropout

    for param in params:
        string = param + ' ' * (5 - len(param))
        print(f'{string}:   {params[param]}')
    print('=' * 50)


def show_smiles_vae_hyperparamaters(args):
    # Hyper-parameters
    params = {}
    print('\n\nSmilesVAE Hyperparameter Information:')
    print('=' * 50)
    params['VALID_SMILES_FILE'] = args.valid_smiles_file
    params['SMILES_EPOCHS'] = args.smiles_epochs
    params['EMB_SIZE'] = args.emb_size
    params['HIDDEN_SIZE'] = args.hidden_size
    params['NUM_LAYERS'] = args.num_layers
    params['SMILES_LR'] = args.smiles_lr
    params['SMILES_DROUPOUT'] = args.smiles_dropout
    params['TRAIN_RATE'] = args.train_rate

    for param in params:
        string = param + ' ' * (5 - len(param))
        print(f'{string}:   {params[param]}')
    print('=' * 50)


def show_other_hyperparamaters(args):
    # Hyper-parameters
    params = {}
    print('\n\nOther Hyperparameter Information:')
    print('=' * 50)
    params['PROTEIN_NAME'] = args.protein_name
    params['SOURCE_PATH'] = args.source_path
    params['GEN_PATH'] = args.gen_path
    params['candidate_num'] = args.candidate_num

    for param in params:
        string = param + ' ' * (5 - len(param))
        print(f'{string}:   {params[param]}')
    print('=' * 50)


# =========================================================================
def show_density(args, figure_path, row_num, trained_gene_vae=None, rng=None):
    file_name = os.path.dirname(figure_path)
    if not os.path.exists(file_name):
        os.makedirs(file_name)
    """
    real_genes：扰动后的表达谱
    target_genes：原始表达谱
    
    """
    # Real gene expression profile data loading
    # 需要变为对照组基因,真实基因获取用于生成表达谱编码
    real_genes = pd.read_csv(args.gene_expression_file_path + args.cell_name + '.csv', sep=','
                             , names=['smiles'] + ['gene' + str(i) for i in range(1, args.gene_num + 1)], )
    target_gene = pd.read_csv("datasets/LINCS/land_MCF7_ctr.csv", sep=',', )
    target_gene = target_gene.iloc[:, 1:]
    target_gene = target_gene.sample(real_genes.shape[0], random_state=42, replace=True)

    ctr_genes = pd.DataFrame(target_gene.values)
    ctr_genes = ctr_genes.dropna(how='any')

    real_genes = real_genes.iloc[:, 2:]
    real_genes = real_genes.dropna(how='any')

    # Normalize data per gene
    # ctr_genes = (ctr_genes - ctr_genes.mean())/ctr_genes.std()
    # real_genes = (real_genes - real_genes.mean()) / real_genes.std()

    # Calculate average value
    # 挑选row_num个随机样本行,1个/多个
    if row_num == 1:
        random_rows = np.array([1])
        real_genes = real_genes.iloc[random_rows, :]
    else:
        if rng is None:
            rng = np.random.default_rng()
        random_rows = rng.choice(len(ctr_genes), row_num)

        ctr_genes = ctr_genes.iloc[random_rows, :]
        real_genes = real_genes.iloc[random_rows, :]

    mean_real_all_gene = ctr_genes.mean()

    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['font.family'] = 'sans-serif'

    plt.subplots(figsize=(12, 7))
    plt.title("Data distribution of gene expression profile", fontsize=26)
    plt.xlabel("Values of gene expression profile data", fontsize=26)
    plt.ylabel("Density", fontsize=26)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    color = ["#c9f4ff", "#1781b5"]

    # color = ["#E6FF65","#80D6CE"]
    color = ["#eb5c20","#0cb3ff"]

    # Figure density distribution
    ax = sns.histplot(mean_real_all_gene, bins=50, kde=True, label='Real gene', color=color[0],edgecolor='none',shrink=0.9)
    ax.grid(True, linestyle='--', color='#cfc5bb', alpha=0.4)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(axis='x', which='major', length=8, width=1.5)  # x轴主刻度线长度和宽度
    ax.tick_params(axis='y', which='major', length=8, width=1.5)  # y轴主刻度线长度和宽度
    y_ticks = ax.get_yticks()
    ax.set_ylim(bottom=0, top=y_ticks[-1])

    if trained_gene_vae:
        trained_gene_vae.eval()
        # Reconstructed gene
        inputs = torch.tensor(real_genes.values, dtype=torch.float32).to(get_device())

        _, rec_genes = trained_gene_vae(inputs)

        rec_genes = pd.DataFrame(rec_genes.cpu().detach().numpy())
        # Calculate average value
        mean_rec_gene = rec_genes.mean()

        # Figure density distribution
        ax2 = sns.histplot(mean_rec_gene, bins=50, kde=True,label='Reconstructed gene', color=color[1],edgecolor='none',shrink=0.9)
        ax2.grid(True, linestyle='--', color='#cfc5bb', alpha=0.4)
        for spine in ax2.spines.values():
            spine.set_linewidth(1.5)
        ax2.tick_params(axis='x', which='major', length=8, width=1.5)
        ax2.tick_params(axis='y', which='major', length=8, width=1.5)
        y_ticks2 = ax2.get_yticks()
        ax2.set_ylim(bottom=0, top=y_ticks2[-1])

    plt.legend(loc='upper right',  # 图例位置
               frameon=True,  # 显示边框
               edgecolor='#B2BBBE',  # 边框颜色
               facecolor='white',  # 背景颜色
               framealpha=0.9,  # 边框透明度
               ncol=1,  # 列数
               fontsize=16,  # 字体大小
               labelspacing=0.5,  # 标签间距
               handletextpad=0.5,  # 标记和文本之间的间距
               markerscale=1.0,  # 标记大小
               fancybox=True,  # 使用圆角边框（需要frameon=True）
               shadow=False,  # 是否为图例添加阴影
               borderpad=0.4)  # 边框内边距

    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)


from scipy.stats import gaussian_kde


def show_all_gene_densities(args, trained_gene_vae, rng=None):
    evaluate_file_dir = os.path.dirname(args.one_gene_density_figure)
    os.makedirs(evaluate_file_dir, exist_ok=True)

    show_density(args, args.one_gene_density_figure, 1, trained_gene_vae, rng)
    show_density(args, args.all_gene_density_figure, 10000, trained_gene_vae, rng)


def show_smiles(smile_list, save_path):
    # 确定子图的数量和大小
    num_mols = len(smile_list)
    if num_mols == 1:
        cols = 1
    else:
        cols = 2  # 可以根据需要的列数进行调整
    rows = (num_mols + cols - 1) // cols  # 向上取整以确保有足够的行

    fig, axs = plt.subplots(nrows=rows, ncols=cols, figsize=(10, 5 * rows))  # 调整figsize以适应你的需要

    for i, (smiles, ax) in enumerate(zip(smile_list, axs.flat)):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            Draw.MolToFile(mol, f'{save_path}/mol_{i}.png')
            ax.imshow(imread(f'{save_path}/mol_{i}.png'))
            ax.set_axis_off()  # 关闭坐标轴
            ax.set_title(f'Molecule {i}')
        else:
            ax.text(0.5, 0.5, 'Invalid SMILES', ha='center', va='center')

    plt.tight_layout()
    plt.savefig(f'{save_path}/{num_mols}_mol.png')
    # 显示图形
    plt.show()

def get_ledock_score(smiles, dock_file_dir='./data/ledock', work_dir='./data/ledock_1', save_work_dir=True):
    """Docking scores based on Ledock"""
    root_dir = os.path.dirname(os.path.abspath(__file__))
    assert dock_file_dir != work_dir
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir)
    try:
        shutil.copy(os.path.join(dock_file_dir, "pro.pdb"), work_dir)
        shutil.copy(os.path.join(dock_file_dir, "dock.in"), work_dir)
    except Exception as r:
        print(r)
    os.chdir(work_dir)
    if isinstance(smiles, str):
        try:
            os.system('obabel -:\'{}\' -omol2 -O ./lig.mol2 --gen3D > /dev/null 2>&1'.format(smiles))
            write_smiles_to_file(['./lig.mol2'], './ligands')
            os.system('ledock ./dock.in')
            line_docking_score = linecache.getline('./lig.dok', 2)
            rex = re.search('Score: (.+) kcal/mol', line_docking_score)
            docking_score = float(rex.group(1))  # match the score in the first ()
            os.chdir(root_dir)
            return docking_score
        except Exception as r:
            print(r)
            os.chdir(root_dir)
            return 0.0

    _smiles = [smi for i, smi in enumerate(smiles) if valid_smiles(smi)]
    _id = [i for i, smi in enumerate(smiles) if valid_smiles(smi)]
    write_smiles_to_file(_smiles, './lig.smi')
    os.system('obabel ./lig.smi -omol2 -O ./lig.mol2 --gen3D -m > /dev/null 2>&1')
    # mol_list = [filename for filename in os.listdir('.') if filename.endswith('mol2')]
    mol_list = ['./lig{}.mol2'.format(i + 1) for i in range(len(_smiles))]
    write_smiles_to_file(mol_list, './ligands')
    os.system('ledock ./dock.in')
    score = []
    j = 0
    for i in range(len(smiles)):
        if i not in _id:
            score.append(0.0)
            continue
        line_docking_score = linecache.getline('./lig{}.dok'.format(j+1), 2)
        j = j + 1
        rex = re.search('Score: (.+) kcal/mol', line_docking_score)
        if not rex:
            score.append(0.0)
        else:
            score.append(float(rex.group(1)))  # match the score in the first ()
    os.chdir(root_dir)
    if not save_work_dir:
        os.system("rm -r {}".format(work_dir))
    return score


def get_ledock_score_parallel(smiles:list, n=128, pool='process',
                    dock_file_dir='./data/ledock', work_dir='./data/ledock_',
                    save_work_dir=False):
    scores = []
    smiles_list = np.array_split(smiles, n)
    if pool=='process':
        with ProcessPoolExecutor(max_workers=n) as executor:
            tasks = [executor.submit(get_ledock_score, Smiles, dock_file_dir, work_dir+str(j), save_work_dir) \
                  for j, Smiles in enumerate(smiles_list)]
            wait(tasks, return_when=ALL_COMPLETED)
            for res in tasks:
                scores.extend(res.result())
    elif pool=='thread':
        with ThreadPoolExecutor(max_workers=n) as executor:
            tasks = [executor.submit(get_ledock_score, Smiles, dock_file_dir, work_dir+str(j), save_work_dir) \
                  for j, Smiles in enumerate(smiles_list)]
            wait(tasks, return_when=ALL_COMPLETED)
            for res in tasks:
                scores.extend(res.result())
    else:
        print('please choose the pool type between \'process\' and \'thread\'.')
        return None
    #print(scores)
    return scores
def valid_smiles(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:          # check validity
        return False
    try:                     # check valence, aromaticity, conjugation and hybridization
        Chem.SanitizeMol(mol)
    except:
        return False
    return True
def write_smiles_to_file(smiles_list, fname):
    """Write a list of SMILES to a file."""
    with open(fname, 'w') as f:
        for smiles in smiles_list:
            f.write(smiles + "\n")


def fraction_valid_smiles(smiles):
    """Takes a list of SMILES and returns fraction valid."""
    i = 0
    for smile in smiles:
        if valid_smiles(smile):
            i += 1
    return i / len(smiles)

def unique(arr):
    # Finds unique rows in arr and return their indices
    arr = arr.cpu().numpy()
    arr_ = np.ascontiguousarray(arr).view(np.dtype((np.void, arr.dtype.itemsize * arr.shape[1])))
    _, idxs = np.unique(arr_, return_index=True)
    if torch.cuda.is_available():
        return torch.LongTensor(np.sort(idxs)).cuda()
    return torch.LongTensor(np.sort(idxs))

class MolData(Dataset):
    """Custom PyTorch Dataset that takes a file containing SMILES.

        Args:
                fname : path to a file containing \n separated SMILES.
                voc   : a Vocabulary instance

        Returns:
                A custom PyTorch dataset for training the Prior.
    """

    def __init__(self, smiles_list, voc):
        self.voc = voc
        self.smiles = smiles_list

    def __getitem__(self, i):
        mol = self.smiles[i]
        #tokenized = self.voc.encode(mol)
        # enconded
        encoded = self.voc.encode(mol)
        return torch.tensor(encoded)

    def __len__(self):
        return len(self.smiles)

    def __str__(self):
        return "Dataset containing {} structures.".format(len(self))

    @classmethod
    def collate_fn(cls, arr):
        """Function to take a list of encoded sequences and turn them into a batch"""
        #max_length = max([seq.size(0) for seq in arr])
        max_length = 100

        collated_arr = torch.zeros(len(arr), max_length)
        for i, seq in enumerate(arr):
            seq_tensor = torch.tensor(seq, dtype=torch.long)
            collated_arr[i,:seq_tensor.size(0)] = seq_tensor

        return collated_arr


class Inception(object):
    def __init__(self, voc, memory_max_size=5000, min_similarity=0.4, bulket_max_size=1):
        self.memory: pd.DataFrame = pd.DataFrame(columns=['Smiles','tokens', 'score', 'agent_log_probs', 'likelihood', 'entropy'])
        self.voc = voc
        self.memory_max_size = memory_max_size
        self.min_similarity = min_similarity
        self.bulket_max_size = bulket_max_size

    def add_experience(self, smiles, tokens, score, log_probs, likelihood, entropy):
        df = pd.DataFrame({"Smiles": smiles, "tokens":tokens, "score": score, "agent_log_probs": log_probs, \
                           "likelihood":likelihood, "entropy":entropy})
        #self.memory = self.memory.append(df)
        self.memory = pd.concat([self.memory, df], ignore_index=True)
        self._purge_memory()

    def _purge_memory(self):
        unique_df = self.memory.drop_duplicates(subset=["Smiles"])
        sorted_df = unique_df.sort_values('score', ascending=False)
        self.memory = sorted_df.head(self.memory_max_size)

    # def _load_to_memory(self, scoring_function, prior, smiles):
    #     if len(smiles):
    #         self.evaluate_and_add(smiles, scoring_function, prior)
    #
    # def evaluate_and_add(self, smiles, scoring_function, prior_gene,prior_smile):
    #     if len(smiles) > 0:
    #         score = scoring_function(smiles)
    #         encoded = [self.voc.encode(smile) for smile in smiles]
    #         #encoded = [self.voc.encode(tokenized_i) for tokenized_i in tokenized]
    #         encoded = MolData.collate_fn(encoded)
    #         #likelihood, _ = prior.likelihood(encoded.long())
    #         log_probs, prior_entropy = likelihood(
    #                                                     prior_smile, prior_gene,
    #                                                     encoded.long(), args.latent_size, args.candidate_num,
    #                                                     args.max_len, args.gen_path, args.protein_name,
    #                                                     tokenizer, encoded, device)
    #         likelihood = log_probs.data.cpu().numpy()
    #         scaffold = [self._calculate_scaffold(smi) for smi in smiles]
    #         scaf_fp = [None if scaf is None else Morgan(Chem.MolFromSmiles(scaf), 2, 1024) for scaf in scaffold]
    #         df = pd.DataFrame({"Smiles": smiles, "score": score, "likelihood": likelihood, \
    #                            "Scaffold": scaffold, "Scaf_fp": scaf_fp})
    #         self.memory = self.memory.append(df)
    #         self._purge_memory()

    def sample(self, sample_size) -> Tuple[ List[str], np.array]:
        sample_size = min(len(self.memory), sample_size)
        if sample_size > 0:
            sampled = self.memory.sample(sample_size)
            tokens = sampled["tokens"].to_list()
            scores = sampled["score"].to_list()
            # agent_log_probs = sampled["agent_log_probs"].to_list()
            # entropy = sampled["entropy"].to_list()
            # likelihood = sampled["likelihood"].to_list()
            #encoded = [torch.tensor(self.voc.encode(smile)) for smile in smiles]
            #encoded = [Variable(self.voc.encode(tokenized_i)) for tokenized_i in tokenized]
            # print(tokens)
            # for i, tok in enumerate(tokens):
            #     # 如果 tok 不是 list 或 Tensor，直接跳过
            #     if not isinstance(tok, (list, torch.Tensor)):
            #         print(f"[Skip] 非法类型 token at index {i}: {tok} (type: {type(tok)})")
            #         continue
            #     # 转成 list
            #     if isinstance(tok, torch.Tensor):
            #         tok = tok.view(-1).detach().cpu().tolist()
            #     elif isinstance(tok, list) and isinstance(tok[0], list):
            #         tok = [item for sublist in tok for item in sublist]
            #     # 检查是否存在 NaN 或 None
            #     if any(t is None or (isinstance(t, float) and np.isnan(t)) for t in tok):
            #         print(f"[NaN Detected] Index: {i}, Token: {tok}")

            encoded = MolData.collate_fn(tokens)
            return  encoded, np.array(scores)
        return  [], []

    def save_memory(self, path):
        self.memory[['Smiles', 'tokens', 'score']].to_csv(path, index=None)

    def update_score(self, smiles, score):
        scaffold = [self._calculate_scaffold(smi) for smi in smiles]
        scaf_fp = [None if scaf is None else Morgan(Chem.MolFromSmiles(scaf), 2, 1024) for scaf in scaffold]
        similar_scaf = [self._find_similar_scaffold(scaf) for scaf in scaffold]
        scaffold_count = self.memory.Scaffold.dropna().value_counts()
        bulket_size = [scaffold_count[scaf] if scaf in scaffold_count.keys() else 0 for scaf in similar_scaf]
        score = [0 if _size > self.bulket_max_size else _score for _score, _size in
                 zip(score, bulket_size)]  # penalize score
        score = torch.tensor(score)
        return np.array(score.cpu(), dtype=np.float32)

    def _calculate_scaffold(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            try:
                scaffold = MurckoScaffold.GetScaffoldForMol(mol)
                scaffold_smiles = Chem.MolToSmiles(scaffold, isomericSmiles=False)
            except ValueError:
                return None
        else:
            return None
        return scaffold_smiles

    def _find_similar_scaffold(self, scaffold):
        """
        this function tries to find a "similar" scaffold (according to the threshold set by parameter "minsimilarity") and if at least one
        scaffold satisfies this criteria, it will replace the smiles' scaffold with the most similar one
        -> in effect, this reduces the number of scaffold buckets in the memory (the lower parameter "minsimilarity", the more
           pronounced the reduction)
        generate a "mol" scaffold from the smile and calculate an morgan fingerprint

        :param scaffold: scaffold represented by a smiles string
        :return: closest scaffold given a certain similarity threshold
        """
        if scaffold is not None:
            fp = Morgan(Chem.MolFromSmiles(scaffold), 2, 1024)

            # make a list of the stored fingerprints for similarity calculations
            fps = self.memory.Scaf_fp.dropna().to_list()

            # check, if a similar scaffold entry already exists and if so, use this one instead
            if len(fps) > 0:
                similarity_scores = DataStructs.BulkTanimotoSimilarity(fp, fps)
                closest = np.argmax(similarity_scores)
                if similarity_scores[closest] >= self.min_similarity:
                    scaffold = self.memory.Scaffold.dropna().iloc[closest]
        return scaffold

    def __len__(self):
        return len(self.memory)

def RankingLoss(score,candidate_num, summary_score=None, margin=0, gold_margin=0, gold_weight=1, no_gold=False, no_cand=False):
    ones = torch.ones_like(score)
    loss_func = torch.nn.MarginRankingLoss(0.0)
    TotalLoss = loss_func(score, score, ones)
    # candidate loss
    n = candidate_num
    if not no_cand:
        for i in range(1, n):
            pos_score = score[:-i]
            neg_score = score[i:]
            ones = -torch.ones_like(pos_score)
            loss_func = torch.nn.MarginRankingLoss(margin * i)
            loss = loss_func(pos_score, neg_score, ones)
            TotalLoss += loss
    if no_gold:
        return TotalLoss
    # gold summary loss
    # pos_score = summary_score.expand_as(score)
    # neg_score = score
    # ones = torch.ones_like(pos_score)
    # loss_func = torch.nn.MarginRankingLoss(gold_margin)
    # TotalLoss += gold_weight * loss_func(pos_score, neg_score, ones)
    return TotalLoss


if __name__ == '__main__':
    # path = "results/0/generation/res-AKT1-RNN.csv"
    # dir_name, filename = os.path.split(path)
    # data = pd.read_csv(path)
    # smiles_list = data['smiles'].tolist()
    # show_smiles(smiles_list, dir_name)
    smiles_list = ["Cc1nc(NC(=O)N2CCC[C@H]2C(N)=O)sc1-c1ccnc(C(C)(C)C(F)(F)F)c1"]
    score = get_ledock_score_parallel(smiles_list, n=1, pool='process',
                                      dock_file_dir='data/ledock/PIK3CA',
                                      work_dir='data/ledock/PIK3CA_',
                                      save_work_dir=True)
    print(score)

