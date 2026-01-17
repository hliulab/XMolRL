import os
import torch
import pandas as pd


def generation(model: str,
               smiles_vae, gene_vae,
               test_gene_loader,
               latent_size, candidate_num, max_len,
               gen_path, protein_name,
               tokenizer, rand_z, device):
    #smiles_vae.eval()
    #gene_vae.eval()
    res_smiles = []
    for _, genes in enumerate(test_gene_loader):
        genes = genes.to(device)
        gene_latent_vectors = gene_vae.encode(genes)

        # print("测试数据：",gene_latent_vectors)
        # print(latent_size)

        # if genes.size(0) != 1:
        #     rand_z = torch.randn(genes.size(0), latent_size).to(device)  # [batch_size, latent_size]
        # else:
        #     rand_z = torch.randn(candidate_num, latent_size).to(device)  # [candidate_num, latent_size]
        gene_latent_vectors = gene_latent_vectors.repeat(candidate_num, 1)
        # gene_latent_vectors = gene_latent_vectors * rand_z
        # print("随机向量：",rand_z)
        # rand_z = torch.tensor([[-0.0565, -0.1635, -1.1500, -0.5797, -0.8226, -0.3410, -0.7595, -0.2584,
        #   0.5780, -0.0070,  1.4923,  0.7224,  0.5425,  0.1782,  0.3070, -1.1770,
        #   2.2722,  0.5411, -2.1660,  0.2577, -1.7486, -1.5856,  0.8871,  1.2206,
        #  -0.3165,  1.0862,  1.9533, -1.7126, -0.4711, -0.3561, -0.8842,  1.3108,
        #   0.1115,  1.0355, -0.9223,  0.0904,  0.5263,  0.3562,  0.4287,  0.9573,
        #   1.5245,  1.6269,  0.3878, -1.0004,  0.0179, -1.8311, -0.2837,  0.2688,
        #   0.0713, -0.5568,  1.5421,  1.2208, -0.6601, -1.3455,  0.3637,  1.6424,
        #  -0.6135, -1.2771, -0.5406,  0.1145,  0.6581,  0.0027,  0.1829, -0.4199]]).to(device)
        # rand_z = torch.tensor([[ 0.5727,  1.3163,  0.7581, -0.0056, -1.5631,  0.7281,  0.2942, -0.3268,
        #  -0.7955,  0.5848, -0.5610, -1.9490,  0.5596, -1.3752,  1.4668, -0.7866,
        #  -1.0956,  0.3548,  0.5734,  0.1833, -0.3054, -0.9478, -0.1749, -0.3682,
        #   0.2502,  1.2329,  0.6419, -2.8673, -1.0876,  0.1089,  0.7815, -0.8264,
        #  -2.3658,  0.9900,  0.2019, -0.6760,  0.0892,  1.2252, -0.0933, -0.5970,
        #  -0.3910, -0.8219,  0.8267,  0.6376,  0.6314,  0.3512,  0.0127,  1.6973,
        #  -0.8035, -0.0557,  0.9306,  2.0018, -0.6738,  0.6404, -0.7665, -0.0204,
        #   0.9996, -0.4060,  2.2796,  1.8874, -1.4990,  0.4719,  0.0271, -0.4920]]).to(device)

        # rand_z = rand_z.repeat(candidate_num, 1)
        # print(rand_z)
        # print(gene_latent_vectors)
        dec_sampled_char, log_probs, entropy = smiles_vae.generation(rand_z, max_len, tokenizer, gene_latent_vectors)

        output_smiles = ["".join(tokenizer.decode(
            dec_sampled_char[i].squeeze().detach().cpu().numpy())).strip("^$ ").split("$")[0]
                         for i in range(dec_sampled_char.size(0))]
        res_smiles.append(output_smiles)

    test_data = pd.DataFrame(columns=['SMILES'], data=res_smiles[0])

    if not os.path.exists(gen_path):
        os.makedirs(gen_path)
    test_data.to_csv(gen_path + f'res-{protein_name}-{model}-withprior.csv', index=False)
    return dec_sampled_char,output_smiles,log_probs,entropy
