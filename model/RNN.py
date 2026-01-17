import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
# from utils import *

# ============================================================================
# Define EncoderRNN: encode a batch of SMILES to Z
class EncoderRNN(nn.Module):
    def __init__(
            self,
            emb_size,
            hidden_size,
            num_layers,
            latent_size,
            bidirectional,
            tokenizer,
            dtype=torch.float32,
    ):

        super().__init__()

        self.emb_size = emb_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size

        self.tokenizer = tokenizer
        self.pad = self.tokenizer.pad
        self.vocab_size = tokenizer.n_tokens

        self.num_layers = num_layers
        self.bidirectional = bidirectional
        # 编码层
        self.embedding = nn.Embedding(
            self.vocab_size,
            self.emb_size,
            padding_idx=self.tokenizer.char_to_int[self.pad],
            dtype=dtype,
        )
        # GRU
        self.gru = nn.GRU(
            self.emb_size,
            self.hidden_size,
            num_layers=self.num_layers,
            # dropout=0.1,
            bidirectional=self.bidirectional,
            batch_first=True,
            dtype=dtype,
        )

        self.latent_mean = nn.Linear(self.hidden_size, self.latent_size, dtype=dtype)
        self.latent_logvar = nn.Linear(self.hidden_size, self.latent_size, dtype=dtype)

    def forward(self, inputs):
        # 由SMILES字符串编码器为向量
        # 将每一个字符(seq_len)编码为一个长为128(emb_size)的字符
        # print("输入", inputs[0])
        # print(inputs[0].shape)
        embed = self.embedding(inputs)  # [batch_size, seq_len, emb_size]
        # print("编码后", embed[0])
        # print(embed[0].shape)

        output, hidden = self.gru(
            embed, None
        )#双向GRU的输出会将前向和后向的结果拼接在一起，最后维度会变为2*hidden_size
        #output:[batch_size, seq_len, hidden_size*2], hidden: [batch_size, seq_len, hidden_size]

        output = output[:, -1, :].squeeze(1)  # [batch_size, hidden_size*2] 取最后一个时间步的输出

        if self.bidirectional:
            output = (
                    output[:, : self.hidden_size] + output[:, self.hidden_size:]
            )  # [batch_size, hidden_size]
        else:
            output = output[:, : self.hidden_size]
        # print("输出", output[0])
        # 修改后

        mu = self.latent_mean(output)  # [batch_size, latent_size]
        logvar = self.latent_logvar(output)  # [batch_size, latent_size]
        # print("均值", mu[0])
        # print("对数方差", logvar[0])

        return mu, logvar


# =============================================
#  Define DecoderRNN: decode Z to SMILES
class DecoderRNN(nn.Module):

    def __init__(
            self,
            emb_size,
            hidden_size,
            num_layers,
            latent_size,
            tokenizer,
            dtype=torch.float32,
    ):

        super().__init__()

        self.tokenizer = tokenizer
        self.start = self.tokenizer.start
        self.vocab_size = tokenizer.n_tokens

        self.emb_size = emb_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # self.input_size = latent_size * 2
        self.input_size = latent_size * 2

        self.embedding = nn.Embedding(self.vocab_size, self.emb_size, dtype=dtype)
        self.gru = nn.GRU(
            self.emb_size + self.input_size,
            self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
        )

        self.i2h = nn.Linear(self.input_size, self.hidden_size, dtype=dtype)
        self.out = nn.Linear(
            self.hidden_size + self.input_size, self.vocab_size, dtype=dtype
        )

    def forward(self, inputs: torch.Tensor, z, condition=None, temperature=1.0):

        model_random_state = np.random.RandomState(1988)
        batch_size, n_steps = inputs.size()
        # 全零数组
        outputs = torch.zeros(batch_size, n_steps, self.vocab_size).to(inputs.device)
        # 以1开头
        input = (
                torch.ones([batch_size, 1], dtype=torch.int32)
                * self.tokenizer.char_to_int[self.start]
        )  # [batch_size, 1]
        input = input.to(inputs.device)

        if condition is not None:
            # decode_embed = z+condition
            # rand_z = torch.randn(z.size(0), z.size(1)).to(z.device)
            # decode_embed = torch.cat([rand_z, condition], dim=1)
            # decode_embed = condition
            decode_embed = torch.cat([z, condition], dim=1)
        else:
            # decode_embed = z+z
            # rand_z = torch.randn(z.size(0), z.size(1)).to(z.device)
            # decode_embed = torch.cat([rand_z, z], dim=1)

            decode_embed = torch.cat([z, z], dim=1)
            # decode_embed = z
            # print("无条件", decode_embed)

        hidden = (
            self.i2h(decode_embed).unsqueeze(0).repeat(self.num_layers, 1, 1)
        )  # 沿指定维度重复张量的内容 [1, batch_size, hidden_size]
        # print(model_random_state.rand())
        for i in range(n_steps):
            output, hidden = self.step(
                decode_embed, input, hidden
            )  # output: [batch_size, vocab_size]
            outputs[:, i] = output
            use_teacher_forcing = model_random_state.rand() < temperature

            if use_teacher_forcing:
                input = inputs[:, i]
            else:
                input = torch.multinomial(torch.exp(output), 1)  # [batch_size, 1]

            if input.dim() == 0:
                input = input.unsqueeze(0)

        outputs = outputs.squeeze(1)  # [batch_size, seq_len, vocab_size]

        return outputs

    def step(self, decode_embed, input, hidden):
        # 先将输入编码,先是1作为起始字符
        #pre_input = self.embedding(input) # [batch_size,1, emb_size]
        #print(f"处理前input shape: {pre_input.shape}")  # 检查input经过embedding后的形状
        input = self.embedding(input).squeeze(1)
        #print(f"input shape: {input.shape}")
        #print(f"decode_embed shape: {decode_embed.shape}")  # 检查decode_embed形状
        # 将1和基因编码拼接
        input = torch.cat(
            (input, decode_embed), 1
        )  # [batch_size, emb_size+latent_size+condition_size]
        input = input.unsqueeze(1)  # [batch_size, 1, emb_size+latent_size+condition_size]
        # 将输入输入到GRU中,GRU根据输入(1和基因编码)和隐藏层(由基因编码通过一层线性层进行初始化)
        output, hidden = self.gru(
            input, hidden
        )  # output: [batch_size, 1, hidden_size], hidden: [1, batch_size, hidden_size]
        output = output.squeeze(1)  # [batch_size, hidden_size]
        # 将输出和基因编码拼接
        output = torch.cat(
            (output, decode_embed), 1
        )  # [batch_size, hidden_size+ latent_size+condition_size]
        # 将输出输入到线性层中,得到输出,词汇表的每个词可能性
        output = self.out(output)  # [batch_size, vocab_size]

        return output, hidden


# =============================================
# Define SmilesVAE
class RNNSmilesVAE(nn.Module):

    def __init__(self, encoder, decoder):

        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.criterion = nn.CrossEntropyLoss()

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + eps * std

    def encode(self, inputs):

        # 对输入进行编码,得到均值和方差
        self.mu, self.logvar = self.encoder(inputs)
        # 对均值和方差进行重参数化,得到潜在变量
        z = self.reparameterize(self.mu, self.logvar)
        return z, self.mu, self.logvar

    def decode(self, inputs, latent_smile, latent_gene, temperature):
        # 输入 字符串潜在变量 基因潜在变量
        decoded = self.decoder(inputs, latent_smile, latent_gene, temperature)
        return decoded

    def forward(self, inputs, condition, temperature):

        # 对输入进行编码,得到潜在变量,均值和方差不获取
        latent_smile, _, _ = self.encode(inputs)
        # 根据输入,潜在变量,条件,解码潜在变量,得到解码后的序列
        decoded = self.decode(inputs, latent_smile, condition, temperature)

        return latent_smile, decoded

    def joint_loss(self, decoded, targets, alpha=0.5, beta=1):
        # 计算重构损失和KL散度损失
        # print("最终输出", decoded[0], decoded[0].shape)
        #
        # a = decoded[0].permute(1,0).detach().cpu().numpy()
        # np.savetxt('a1.txt', a, delimiter=' ')
        # decoded = F.softmax(decoded, dim=2)
        decoded = decoded.permute(0, 2, 1)  # [batch_size, vocab_size, seq_len]
        # print(decoded.size())
        # print("最终输出", decoded[0], decoded[0].shape)
        # b = decoded[0].detach().cpu().numpy()
        # print(b)
        # a = b
        #
        # np.savetxt('a.txt', a, delimiter=' ')
        # a = targets[0].detach().cpu().numpy()
        #
        # np.savetxt('t.txt', a, delimiter=' ')
        #
        # print("真实输出", targets[0], targets[0].shape)

        # 交叉熵损失
        rec_loss = self.criterion(decoded, targets)
        # print(rec_loss)
        # input()
        # KL散度损失
        kld_loss = -0.5 * torch.sum(1 + self.logvar - self.mu.pow(2) - self.logvar.exp())

        joint_loss = alpha * rec_loss + (1 - alpha) * beta * kld_loss

        return joint_loss, rec_loss, kld_loss

    def likelihood(self, latent_smile: torch.Tensor, max_len, tokenizer, target,condition=None):
        """
            Retrieves the likelihood of a given sequence

            Args:
                target: (batch_size * sequence_lenghth) A batch of sequences

            Outputs:
                log_probs : (batch_size) Log likelihood for each example*
                entropy: (batch_size) The entropies for the sequences. Not
                                      currently used.
        """
        target = target.long().to(latent_smile.device)
        batch_size, seq_length = target.size()
        start_token = torch.zeros(batch_size, 1).long().to(latent_smile.device)
        start_token[:] = tokenizer.char_to_int[tokenizer.start]

        x = torch.cat((start_token, target[:, 1:]), 1).long()
        #h = self.rnn.init_h(batch_size)
        if condition is not None:
            # decode_embed = latent_smile + condition
            # decode_embed = decode_embed*2
            # print(decode_embed)
            # rand_z = torch.randn(latent_smile.size(0), latent_smile.size(1)).to(latent_smile.device)
            # decode_embed = condition
            decode_embed = torch.cat([latent_smile, condition], 1)
        else:
            # decode_embed = latent_smile
            rand_z = torch.randn(latent_smile.size(0), latent_smile.size(1)).to(latent_smile.device)
            decode_embed = torch.cat([rand_z, latent_smile], 1)
        hidden = (
            self.decoder.i2h(decode_embed)
            .unsqueeze(0)
            .repeat(self.decoder.num_layers, 1, 1)
        )  # [1, batch_size, hidden_size]
        log_probs = torch.zeros(batch_size).to(latent_smile.device)
        entropy = torch.zeros(batch_size).to(latent_smile.device)
        for step in range(max_len):
            output, hidden = self.decoder.step(
                decode_embed, x[:,step], hidden
            )  # output: [batch_size, vocab_size}
            # logits, h = self.rnn(x[:, step], h)
            log_prob = F.log_softmax(output, dim=1)
            # print(f"likelihood_log_prob:{log_prob}")
            # print(f"target:{target[:,step]}")
            prob = F.softmax(output, dim=1)
            log_probs += NLLLoss(log_prob, target[:, step])
            # print(f"likelihood_log_probs:{log_probs}")
            entropy += -torch.sum((log_prob * prob), 1)
        return log_probs, entropy

    def generation(self, latent_smile: torch.Tensor, max_len, tokenizer, condition=None):

        batch_size = latent_smile.size(0)
        # Pre-define the output size
        generated_smiles_tokens = torch.zeros(batch_size, max_len).to(latent_smile.device)
        # Intput for one time step
        inputs = (
                torch.ones([batch_size, 1], dtype=torch.int32)
                * tokenizer.char_to_int[tokenizer.start]
        )  # [batch_size, 1]
        inputs = inputs.to(latent_smile.device)

        if condition is not None:
            # decode_embed = latent_smile + condition
            # decode_embed = decode_embed*2
            # print(decode_embed)
            # rand_z = torch.randn(latent_smile.size(0), latent_smile.size(1)).to(latent_smile.device)
            # decode_embed = condition
            decode_embed = torch.cat([latent_smile, condition], 1)
        else:
            # decode_embed = latent_smile
            rand_z = torch.randn(latent_smile.size(0), latent_smile.size(1)).to(latent_smile.device)
            decode_embed = torch.cat([rand_z, latent_smile], 1)
        # print(decode_embed)
        # 利用decode_embed初始化hidden,含有编码信息
        hidden = (
            self.decoder.i2h(decode_embed)
            .unsqueeze(0)
            .repeat(self.decoder.num_layers, 1, 1)
        )  # [1, batch_size, hidden_size]
        # 分子生成
        log_probs = torch.zeros(batch_size).to(latent_smile.device)
        entropy = torch.zeros(batch_size).to(latent_smile.device)
        for i in range(max_len):
            output, hidden = self.decoder.step(
                decode_embed, inputs, hidden
            )  # output: [batch_size, vocab_size}

            #--new add
            prob = F.softmax(output,dim=1)
            log_prob = F.log_softmax(output,dim=1)
            # print(f"generation_log_prob:{log_prob}")
            # output = F.softmax(output, dim=1)
            # output = torch.exp(output)
            # output = F.exp(output,dim=1)
            # def top_p_sampling(prob, p=0.9):
            #     sorted_probs, sorted_indices = torch.sort(prob, descending=True, dim=1)  # 按概率排序
            #     cumulative_probs = torch.cumsum(sorted_probs, dim=1)  # 计算累积概率
            #     mask = cumulative_probs > p  # 选取累积概率超过 p 的部分
            #
            #     sorted_probs[mask] = 0  # 把低概率 token 置零
            #     prob_sum = sorted_probs.sum(dim=1, keepdim=True)
            #
            #     # 避免除 0
            #     sorted_probs = sorted_probs / (prob_sum + 1e-8)
            #
            #     # 防止 NaN
            #     sorted_probs = sorted_probs.clamp(min=0)
            #
            #     # 采样
            #     sampled_indices = torch.multinomial(sorted_probs, 1)
            #     return sorted_indices.gather(1, sampled_indices)
            #
            # inputs = top_p_sampling(prob, p=0.9)
            '''top_k
            top_k = 10  # 只从概率最高的 10 个 token 里采样
            values, indices = torch.topk(prob, top_k, dim=1)
            normalized_probs = values / values.sum(dim=1, keepdim=True)
            inputs = torch.multinomial(normalized_probs, 1)
            inputs = indices.gather(1, inputs)  # 转换回原始索引
            inputs = inputs.view(-1)'''
            inputs = torch.multinomial(prob, 1).view(-1)  # [batch_size, 1]
            # print(f"inputs:{inputs}")
            generated_smiles_tokens[:, i] = inputs  # [batch_size, max_len]
            #print(generated_smiles_tokens)
            #print(generated_smiles_tokens.shape)
            log_probs+=NLLLoss(log_prob,inputs)
            # print(f"generation_log_probs:{log_probs}")
            entropy+=-torch.sum((log_prob*prob),1)
        # for i in range(max_len):
        #     output, hidden = self.decoder.step(
        #         decode_embed, inputs, hidden
        #     )  # output: [batch_size, vocab_size}
        #     # output = F.softmax(output, dim=1)
        #     output = torch.exp(output)
        #     top3_, top3_indices = torch.topk(output, 3, dim=1)  # [batch_size, 3]
        #    # print("top3", top3_)
        #     #print("top3_indices", top3_indices)
        #     sampled_indices_one_hot = torch.multinomial(F.softmax(top3_, dim=1), num_samples=1)
        #     sampled_indices = sampled_indices_one_hot.squeeze(1)
        #     #print("采样", sampled_indices)
        #     sampled_values = top3_indices[torch.arange(batch_size), sampled_indices]
        #     # sampled_indices_sequence[:, i] =  sampled_indices
        #     inputs = sampled_values.unsqueeze(1)  # [batch_size, 1]
        #
        #     generated_smiles_tokens[:, i] = inputs.squeeze(1)  # [batch_size, max_len]
        #
        return generated_smiles_tokens,log_probs,entropy

    def load_model(self, path):
        weights = torch.load(path, map_location=torch.device('cuda:1'))
        self.load_state_dict(weights)

    def save_model(self, path):
        torch.save(self.state_dict(), path)


def NLLLoss(inputs, targets):
    """
        Custom Negative Log Likelihood loss that returns loss per example,
        rather than for the entire batch.

        Args:
            inputs : (batch_size, num_classes) *Log probabilities of each class*
            targets: (batch_size) *Target class index*

        Outputs:
            loss : (batch_size) *Loss for each example*
    """


    loss = -torch.gather(inputs, 1, targets.unsqueeze(1))  # (batch_size, 1)

    # 将损失维度压缩，返回每个样本的损失
    return loss.squeeze(1)  # (batch_size,)