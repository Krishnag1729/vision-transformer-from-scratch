# config.py

num_classes = 10
batch_size = 64
num_channels = 1
img_size = 28
patch_size = 7
embedding_dim = 64
attention_heads = 4
transformer_blocks = 4
learning_rate = 0.001
epochs = 5
mlp_hidden_nodes = 128

num_patches = (img_size // patch_size) ** 2