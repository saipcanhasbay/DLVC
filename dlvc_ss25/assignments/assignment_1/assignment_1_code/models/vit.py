"""
We adapted our implementation from the Machine Machine Learning from Visual
Computing course. Our main influences are [1, 2, 3].

[1] Vaswani et al (2017). Attention Is All You Need. https://doi.org/10.48550/arXiv.1706.03762
[2] Dosovitskiy et al (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. https://doi.org/10.48550/arXiv.2010.11929
[3] Vision Transformers, Explained, Skylar Jean Callis, 2024, https://towardsdatascience.com/vision-transformers-explained-a9d07147e4c8
[4] Position Embeddings for Vision Transformers, Explained, Skylar Jean Callis, 2024, https://towardsdatascience.com/position-embeddings-for-vision-transformers-explained-a6f9add341d5
[5] Attention for Vision Transformers, Explained, Skylar Jean Callis, 2024, https://towardsdatascience.com/attention-for-vision-transformers-explained-70f83984c673
"""

from pathlib import Path
import torch
from torch import nn
import numpy as np


class MLP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        channels=None,
    ):
        """
        Initializes the attention module. For a detailed discussion of Attention
        for Vision Transformers see [1].

        Args:
            dim (int): Input size of a single token (i.e., token length).
            num_heads (int): Number of attention heads.
            qkv_bias (bool): True, if the QKV layer learns additive bias.
            qk_scale (None or, float): Value that scales the Q and K. If None, Q and K are scaled by `head_dim**(-0.5)`.
            channels (int or None): Resulting size of a single token. If None, initialized with `dim`.

        [1] Attention for Vision Transformers, Explained, Skylar Jean Callis, 2024, https://towardsdatascience.com/attention-for-vision-transformers-explained-70f83984c673
        """

        super().__init__()

        if channels is not None:
            if channels % num_heads != 0:
                raise ValueError(
                    "Channels must be evenly divisible by the number of heads."
                )
        else:
            channels = dim

        self.num_heads = num_heads
        self.channels = channels
        self.head_dim = self.channels // self.num_heads
        self.QK_scale = qk_scale or self.head_dim ** (-0.5)

        """
        Initialize Layers.

        Projection is defined such that each token gets projected from starting
        length (dim) to the channel length (channels) for each Q, K and V matrices.

        Number of weights in the QKV projection layer are equal to 
        `dim * channels * 3`.

        Number of weights in the final projection layer are equal to `channels`.
        """
        self.QKV = nn.Linear(dim, channels * 3, bias=qkv_bias)
        self.projection = nn.Linear(channels, channels)

    def forward(self, x):
        """
        Forward pass of the MultiHeadAttention layer.

        For a detailed discussion of Attention for Vision Transformers see [1].

        Args:
            x (torch.Tensor): Input tensor with shape (B, N, C), where
                B is the batch size, N is the number of elements (e.g., sequence length),
                and C is the feature dimension.

        Returns:
            torch.Tensor: Output tensor after attention mechanism.
            torch.Tensor: Attention weights. (For visualization purposes)

        [1] Attention for Vision Transformers, Explained, Skylar Jean Callis, 2024, https://towardsdatascience.com/attention-for-vision-transformers-explained-70f83984c673
        """

        batch_size, num_tokens, token_len = x.shape
        residual = x

        """
        Calculate the Q(ueries), K(eys), V(alues) matrices using a learnable
        linear layer. It changes the length of the tokens into channels.
        The computed QKV value is reshaped into
        [batch_size, num_tokens, 3, num_heads, head_dim] and then permuted to
        get a shape of [3, batch_size, num_heads, num_tokens, head_dim] to
        extract Q, K, V matrices.
        """

        QKV = self.QKV(x)
        QKV = QKV.reshape(
            batch_size, num_tokens, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        Q, K, V = QKV[0], QKV[1], QKV[2]

        """
        Attention is calculated as

            x = Attention(Q, K, V) = matmul(softmax(A), V),

        where A is the raw attention score and defined as

            A = matmul(Q, K^T) / sqrt(d_k),

        and d_k is the dimensions of the keys (or, the key token length). Note
        that by default `QK_scale = 1 / sqrt(d_k) = head_dim^(-0.5)`.

        A is a [batch_size, num_heads, num_tokens, num_tokens] shaped tensor.
        """
        Q = Q * self.QK_scale
        attention = Q.matmul(K.transpose(-2, -1)).softmax(dim=-1)
        attnDotV = attention.matmul(V)

        """
        Assingn evaluated attention to x.
        Reshape to remove the num_heads dimension, the resulting shape becomes
        [batch_size, num_tokens, channels]
        """
        x = attnDotV.transpose(1, 2).reshape(
            batch_size, num_tokens, self.channels
        )

        """
        Apply the projection by feeding x through the learnable layer. The shape
        remains the same (i.e., [batch_size, num_tokens, channels]).
        """
        x = self.projection(x)

        """Apply residual connection."""
        x = residual + x

        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        drop=0.0,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
        )
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x):
        y = self.attn(self.norm1(x))
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding
    """

    def __init__(self, img_size, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        num_patches = (img_size // patch_size) * (img_size // patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class VisionTransformer(nn.Module):
    """
    Vision Transformer
    """

    def __init__(
        self,
        image_size,
        patch_size,
        num_classes,
        dim,
        depth,
        heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        pool="cls",
        dropout=0.0,
        **kwargs,
    ):
        super().__init__()
        self.num_features = self.embed_dim = dim

        self.patch_embed = PatchEmbed(
            img_size=image_size,
            patch_size=patch_size,
            embed_dim=self.embed_dim,
        )

        """
        We initialize the prediction token (cls_token) with tensor of zeroes.
        This token is used at the output of the encoding blocks to make a prediction.
        After passing the encoder blocks, its values changes (it gains information from the other image tokens).
        Note that is is a learnable parameter (i.e., `nn.Parameter`).
        """
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        """
        The position embedding helps the transformer to understand the order of patches.
        Counting patch embeddings (one per patch), and the extra prediction token, 
        we end up with a total of num_patches + 1 tokens for each image.

        We use learnable embeddings as in [1], but note that fixed embedding (e.g.,
        sinusoidal encoding) as in [2] is a possibility. For details, see also
        the discussion [3].

        Alternative:
        self.pos_embed = nn.Parameter(
            data=self.get_sinusoid_encoding(
                num_tokens=num_patches + 1, embed_dim=self.embed_dim
            )
        )

        [1] Vaswani et al (2017). Attention Is All You Need. https://doi.org/10.48550/arXiv.1706.03762
        [2] Dosovitskiy et al (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. https://doi.org/10.48550/arXiv.2010.11929
        [3] Position Embeddings for Vision Transformers, Explained, Skylar Jean Callis, 2024, https://towardsdatascience.com/position-embeddings-for-vision-transformers-explained-a6f9add341d5
        """
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(
            torch.zeros(1, (num_patches + 1), self.embed_dim)
        )

        assert pool in {
            "cls",
            "mean",
        }, "pool type must be either cls (cls token) or mean (mean pooling)"

        self.pool = pool

        # stochastic depth decay rule
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=dim,
                    num_heads=heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    norm_layer=norm_layer,
                    drop=dropout,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(dim)

        # classifier head
        self.mlp_head = nn.Linear(dim, num_classes)

    def prepare_tokens(self, x):
        """
        Prepares input tokens for a transformer model.

        Args:
            x (torch.Tensor): Input tensor with shape (B, nc, w, h).

        Returns:
            torch.Tensor: Processed tokens with positional encoding and [CLS] token.

        Note:
            Assumes the presence of attributes: patch_embed, cls_token, pos_embed.
        """
        B, nc, w, h = x.shape

        """
        Patch linear embedding.
        Apply projection; shape: [B, num_patches, dim]
        """
        x = self.patch_embed(x)

        """Add the [CLS] token to the embed patch tokens"""

        # expand tokens according to the batch size, shape: [B, 1, dim]
        expanded_cls_token = self.cls_token.expand(B, -1, -1)

        # concatanate the expanded prediction token to the image tokens
        # shape: [B, num_patches + 1, dim], +1 from the prediction token
        x = torch.cat((expanded_cls_token, x), dim=1)

        """
        Add positional encoding to each token.
        Shape remains the same (i.e., [B, num_patches + 1, dim]).
        """
        x = x + self.pos_embed

        return x

    def forward(self, x):
        x = self.prepare_tokens(x)
        for blk in self.blocks:
            x = blk(x)

        x = x.mean(dim=1) if self.pool == "mean" else x[:, 0]
        x = self.norm(x)
        x = self.mlp_head(x)
        return x

    @staticmethod
    def get_sinusoid_encoding(num_tokens, embed_dim):
        """
        This function is suggested [1] to be used for the positional embedding.
        For a deeper insight see also [2].

        [1] Vision Transformers, Explained, Skylar Jean Callis, 2024, https://towardsdatascience.com/vision-transformers-explained-a9d07147e4c8
        [2] Position Embeddings for Vision Transformers, Explained, Skylar Jean Callis, 2024, https://towardsdatascience.com/position-embeddings-for-vision-transformers-explained-a6f9add341d5

        Make Sinusoid Encoding Table.

        Args:
            num_tokens (int): number of tokens
            embed_dim (int): length of a token

        Returns:
            (torch.FloatTensor) sinusoidal position encoding table
        """

        def get_position_angle_vec(i):
            return [
                i / np.power(10000, 2 * (j // 2) / embed_dim)
                for j in range(embed_dim)
            ]

        sinusoid_table = np.array(
            [get_position_angle_vec(i) for i in range(num_tokens)]
        )
        sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
        sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])

        return torch.FloatTensor(sinusoid_table).unsqueeze(0)

    def save(self, save_dir: Path, suffix=None):
        """
        Saves the model, adds suffix to filename if given
        """
        # ensure given directory exist
        if not save_dir.exists():
            raise ValueError("Given path `save_dir` does not exist.")

        # create save path and add suffix if necessary
        if suffix:
            # ensure suffix is type string
            if not isinstance(suffix, str):
                raise ValueError("The type of `suffix` is not string.")
            save_path = save_dir.joinpath(f"model_{suffix}.pth")
        else:
            save_path = save_dir.joinpath("model.pth")

        torch.save(self.state_dict(), save_path)

    def load(self, path, device=None):
        """
        Loads model from path
        """
        path = Path(path)
        # ensure given path exists
        if not path.exists():
            raise ValueError("Given path does not exist.")

        # load parameters and buffers from state_dict
        state_dict = torch.load(path, map_location=device)
        self.load_state_dict(state_dict)
