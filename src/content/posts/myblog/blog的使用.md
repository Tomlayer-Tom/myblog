---
title: markdown使用方法（防止忘记）
published: 2026-05-30
description: 如何编写博客
tags: [使用方法]
category: 网站使用
draft: false
image: "./图片1.jpg"
---

## 目录
1. [关于文字编写](#jump1)
2. [关于链接跳转与视频在线播放](#jump2)
3. [关于代码高光与折叠](#jump3)
4. [关于如何编写目录与跳转链接](#jump4)

以下是一些关于网站的编写方法


### <span id="jump1">1. 文字编写部分</span>

直接编写内容就像这样
```
直接写出内容
```
---
像现在这样子把上下线分割开的方法
```
利用三个横杠(如下)
---
中间文字随意，那个杠你杠哪隔哪里
---
```
---
分割有了，那不分割怎么换行呢  
一般直接在编写里面换行是不行的需要该行空两格  
再换行，就像下面这样
```
zzz  (结尾空两格)
换行
```
接下来是一些简单的提示语句  
:::note[注释]
内容
:::
:::tip[提示]
内容
:::
:::important[重点]
内容
:::
:::warning[警告]
内容
:::
:::caution[注意]
内容
:::
写的方法如下
```
:::note[注释]
内容
:::
:::tip[提示]
内容
:::
:::important[重点]
内容
:::
:::warning[警告]
内容
:::
:::caution[注意]
内容
:::
```
当然还有其他方法
比如
>[!NOTE]
>[内容]

>[!TIP]
>[内容]

>[!WARNING]
>[内容]


这种的限制就挺多的不是很好使用就是了
方法如下
```
>[!NOTE]
>[内容]

>[!TIP]
>[内容]


>[!WARNING]
>[内容]

```
---
### <span id="jump2">2. 链接跳转与视频在线播放</span>
超链接的表示方法
[bilibili](https://www.bilibili.com/)
```
[bilibili](https://www.bilibili.com/)
```
视频在线播放的方法，只要改动其中的bvid就可以了
<iframe width="100%" height="468" src="//player.bilibili.com/player.html?bvid=BV1CaVg6MEJz&p=1" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"> </iframe>

```
<iframe width="100%" height="468" src="//player.bilibili.com/player.html?bvid=改动这里就行&p=1" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"> </iframe>
```
---
### <span id="jump3">3. 关于代码编写部分</span>
关于写代码的  
如何在这个网站上写代码呢,下面这个就是简单的一个神经网络的算法

```
import numpy as np
 
# 固定随机种子，保证每次运行结果一致
np.random.seed(42)
 
# ========== 1. 数据集定义 ==========
# XOR 问题的输入与输出
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])
 
y = np.array([[0], [1], [1], [0]])  # 目标输出（异或结果）
 
# ========== 2. 定义激活函数 ==========
def sigmoid(x):
    """Sigmoid 激活函数：将值压缩到 (0,1)"""
    return 1 / (1 + np.exp(-x))
 
def sigmoid_derivative(x):
    """Sigmoid 导数，用于反向传播"""
    return x * (1 - x)
 
# ========== 3. 网络结构参数 ==========
input_size = 2     # 输入层节点数
hidden_size = 3    # 隐藏层节点数
output_size = 1    # 输出层节点数
lr = 0.1           # 学习率
epochs = 10000     # 训练迭代次数
 
# ========== 4. 权重和偏置初始化 ==========
W1 = np.random.uniform(-1, 1, (input_size, hidden_size))
b1 = np.zeros((1, hidden_size))
W2 = np.random.uniform(-1, 1, (hidden_size, output_size))
b2 = np.zeros((1, output_size))
 
# ========== 5. 开始训练 ==========
for epoch in range(epochs):
    # ---- 前向传播 ----
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)
 
    final_input = np.dot(hidden_output, W2) + b2
    final_output = sigmoid(final_input)
 
    # ---- 计算误差 ----
    error = y - final_output
 
    # ---- 反向传播 ----
    d_output = error * sigmoid_derivative(final_output)
    d_hidden = np.dot(d_output, W2.T) * sigmoid_derivative(hidden_output)
 
    # ---- 更新权重与偏置 ----
    W2 += np.dot(hidden_output.T, d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr
    W1 += np.dot(X.T, d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr
 
    # 每 1000 次打印一次误差
    if epoch % 1000 == 0:
        loss = np.mean(np.abs(error))
        print(f"Epoch {epoch}, Loss: {loss:.4f}")
 
# ========== 6. 输出结果 ==========
print("\n训练完成后的预测输出：")
print(final_output)
```
很容易发现问题，一方面太长，一方面没有编辑器高光
解决方法：
```python collapse={5-40, 45-60}
import numpy as np
 
# 固定随机种子，保证每次运行结果一致
np.random.seed(42)
 
# ========== 1. 数据集定义 ==========
# XOR 问题的输入与输出
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])
 
y = np.array([[0], [1], [1], [0]])  # 目标输出（异或结果）
 
# ========== 2. 定义激活函数 ==========
def sigmoid(x):
    """Sigmoid 激活函数：将值压缩到 (0,1)"""
    return 1 / (1 + np.exp(-x))
 
def sigmoid_derivative(x):
    """Sigmoid 导数，用于反向传播"""
    return x * (1 - x)
 
# ========== 3. 网络结构参数 ==========
input_size = 2     # 输入层节点数
hidden_size = 3    # 隐藏层节点数
output_size = 1    # 输出层节点数
lr = 0.1           # 学习率
epochs = 10000     # 训练迭代次数
 
# ========== 4. 权重和偏置初始化 ==========
W1 = np.random.uniform(-1, 1, (input_size, hidden_size))
b1 = np.zeros((1, hidden_size))
W2 = np.random.uniform(-1, 1, (hidden_size, output_size))
b2 = np.zeros((1, output_size))
 
# ========== 5. 开始训练 ==========
for epoch in range(epochs):
    # ---- 前向传播 ----
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)
 
    final_input = np.dot(hidden_output, W2) + b2
    final_output = sigmoid(final_input)
 
    # ---- 计算误差 ----
    error = y - final_output
 
    # ---- 反向传播 ----
    d_output = error * sigmoid_derivative(final_output)
    d_hidden = np.dot(d_output, W2.T) * sigmoid_derivative(hidden_output)
 
    # ---- 更新权重与偏置 ----
    W2 += np.dot(hidden_output.T, d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr
    W1 += np.dot(X.T, d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr
 
    # 每 1000 次打印一次误差
    if epoch % 1000 == 0:
        loss = np.mean(np.abs(error))
        print(f"Epoch {epoch}, Loss: {loss:.4f}")
 
# ========== 6. 输出结果 ==========
print("\n训练完成后的预测输出：")
print(final_output)
```

只需要在三个点加上前后缀就行了
```
```python collapse={5-40, 45-60}
```
---

### <span id="jump4">4. 目录编写与跳转链接</span>
如下
```
## 目录
1. [目录1](#jump1)
2. [目录2](#jump2)

---
### <span id="jump1">1. 目录1</span>
---
### <span id="jump2">2. 目录2</span>

```

好了就先说怎这么多有再加再该后面补充