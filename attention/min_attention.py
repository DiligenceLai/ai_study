import numpy as np

# 固定随机种子，保证每次运行结果一致，方便调试与对比
np.random.seed(0)

# X: 输入序列，形状 (seq_len, d_model) = (3, 4)
#    3 个 token（比如 3 个词），每个 token 用 4 维向量表示
X = np.random.randn(3, 4)

# 三个可学习的投影矩阵，形状 (d_model, d_kv) = (4, 4)
# 这里为了最小化实现，Q/K/V 的输出维度都等于输入维度 4
W_q = np.random.randn(4, 4)  # 把 X 投影成 Query（查询）
W_k = np.random.randn(4, 4)  # 把 X 投影成 Key  （键）
W_v = np.random.randn(4, 4)  # 把 X 投影成 Value（值）

# 第一步：由 X 生成 Q、K、V
# 矩阵乘法: (3, 4) @ (4, 4) -> (3, 4)
# 每个 token 的向量都被线性变换到对应的 Q/K/V 空间
Q = X @ W_q
K = X @ W_k
V = X @ W_v

print(Q.shape, K.shape, V.shape)

# 第二步：计算注意力分数（相似度矩阵）
# Q @ K.T: (3, 4) @ (4, 3) -> (3, 3)
# scores[i][j] 表示第 i 个 token 的 Query 与第 j 个 token 的 Key 的点积相似度
scores = Q @ K.T

# 第三步：缩放
# 除以 sqrt(d_k)，防止点积随维度增大而数值过大，导致 softmax 进入饱和区、梯度变小
d_k = Q.shape[-1]  # = 4
scores = scores / np.sqrt(d_k)

# 第四步：softmax，把每行分数转成概率分布（每行之和为 1）
# 减去每行最大值是为了数值稳定，避免 exp 溢出
# 结果 attn[i][j] 表示第 i 个 token 对第 j 个 token 的注意力权重
attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
attn = attn / attn.sum(axis=-1, keepdims=True)

# 第五步：用注意力权重对 V 加权求和
# attn @ V: (3, 3) @ (3, 4) -> (3, 4)
# 每个 token 的输出都是所有 token 的 Value 按注意力权重的加权平均
out = attn @ V

# 打印结果，便于观察
np.set_printoptions(precision=4, suppress=True)
print("Q:\n", Q)
print("K:\n", K)
print("V:\n", V)
print("注意力权重 attn:\n", attn)
print("输出 out:\n", out)
print("每行权重之和:", attn.sum(axis=-1))
