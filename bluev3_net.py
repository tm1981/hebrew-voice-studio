"""BlueV3's text encoder and flow model in PyTorch, for "Closer match" (bluev3_match.py): its ONNX
files can read, but a voice can't be tuned through them.

Written after BlueTTS's training/t2l/models (https://github.com/maxmelichov/BlueTTS, 261a785), cut down
to the one shape the released checkpoint has. The names of the parts are the checkpoint's.

MIT License, Copyright (c) 2025 Blue. Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation files (the "Software"), to deal in the
Software without restriction, including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions: The above copyright notice and
this permission notice shall be included in all copies or substantial portions of the Software. THE
SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Shapes: text and latents are [batch, channels, time], a style is [batch, 50, 256], a mask is
[batch, 1, time] with 1 where a row has content.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

STYLE, TEXT, LATENT, HIDDEN, TIME = 256, 256, 144, 512, 64
ATTENTION_SCALE = 1 / 16


class Linear(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)

    def forward(self, x):
        return self.linear(x)


class Norm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ConvNeXt(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.dwconv = nn.Conv1d(channels, channels, 5, groups=channels, dilation=dilation)
        self.norm = Norm(channels)
        self.pwconv1 = nn.Conv1d(channels, 4 * channels, 1)
        self.pwconv2 = nn.Conv1d(4 * channels, channels, 1)
        self.gamma = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x, mask):
        x = x * mask
        # past its end a padded row repeats its last frame, so it reads as it would alone
        last = (mask.sum(-1, keepdim=True).long() - 1).clamp(min=0)
        y = x + x.gather(2, last.expand(-1, x.shape[1], 1)) * (1 - mask)
        y = self.dwconv(F.pad(y, (self.pad, self.pad), mode="replicate")) * mask
        y = self.pwconv2(F.gelu(self.pwconv1(self.norm(y))))
        return (x + self.gamma * y) * mask


class ConvStack(nn.Module):
    def __init__(self, channels, dilations):
        super().__init__()
        self.convnext = nn.ModuleList(ConvNeXt(channels, d) for d in dilations)

    def forward(self, x, mask):
        for block in self.convnext:
            x = block(x, mask)
        return x


class Attention(nn.Module):
    """From x to a context: the words, by position (rotary), or the style, by its keys (tanh)."""

    def __init__(self, channels, context, units, heads, rotary=False):
        super().__init__()
        self.heads = heads
        self.W_query, self.W_key = Linear(channels, units), Linear(context, units)
        self.W_value, self.out_fc = Linear(context, units), Linear(units, channels)
        size = units // heads
        theta = 10.0 / 10000 ** (torch.arange(0, size, 2, dtype=torch.float32) / size) if rotary else None
        self.register_buffer("theta", theta, persistent=False)

    def _split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def _rotate(self, x, mask):
        """Positions are fractions of the row's length, so text and speech line up."""
        position = torch.arange(x.shape[2], device=x.device)[None, :, None] / mask.sum((1, 2)).view(-1, 1, 1)
        angle = (position * self.theta)[:, None]
        a, b = x.chunk(2, -1)
        return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1)

    def forward(self, x, keys, values, mask, context_mask=None):
        q, k, v = self._split(self.W_query(x.transpose(1, 2))), self.W_key(keys), self._split(self.W_value(values))
        seen = None
        if self.theta is None:
            k = self._split(torch.tanh(k))
        else:
            q, k = self._rotate(q, mask), self._rotate(self._split(k), context_mask)
            seen = context_mask[:, None] > 0
        out = F.scaled_dot_product_attention(q, k.expand(len(q), -1, -1, -1), v, seen, scale=ATTENTION_SCALE)
        return self.out_fc(out.transpose(1, 2).flatten(2)).transpose(1, 2) * mask


class RelativeAttention(nn.Module):
    """Self-attention over the text that also knows how far apart two letters are, up to 4."""

    WINDOW = 4

    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.conv_q, self.conv_k, self.conv_v, self.conv_o = (nn.Conv1d(channels, channels, 1) for _ in range(4))
        self.emb_rel_k, self.emb_rel_v = (nn.Parameter(torch.zeros(1, 2 * self.WINDOW + 1, channels // heads)) for _ in range(2))

    def forward(self, x, mask):
        q, k, v = (conv(x).unflatten(1, (self.heads, -1)).transpose(2, 3) for conv in (self.conv_q, self.conv_k, self.conv_v))
        q = q * q.shape[-1] ** -0.5
        place = torch.arange(x.shape[2], device=x.device)
        apart = place[None] - place[:, None]
        near = (apart.abs() <= self.WINDOW)[..., None]
        apart = apart.clamp(-self.WINDOW, self.WINDOW) + self.WINDOW
        scores = q @ k.transpose(-2, -1) + torch.einsum("bhld,ljd->bhlj", q, self.emb_rel_k[0][apart] * near)
        scores = scores.masked_fill(mask[..., None] * mask[:, :, None] == 0, -1e4)
        weights = scores.softmax(-1)
        out = weights @ v + torch.einsum("bhlj,ljd->bhld", weights, self.emb_rel_v[0][apart] * near)
        return self.conv_o(out.transpose(2, 3).flatten(1, 2))


class FeedForward(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv_1, self.conv_2 = nn.Conv1d(channels, 4 * channels, 1), nn.Conv1d(4 * channels, channels, 1)

    def forward(self, x, mask):
        return self.conv_2(F.relu(self.conv_1(x * mask))) * mask


class SelfAttention(nn.Module):
    def __init__(self, channels, layers=4, heads=4):
        super().__init__()
        self.attn_layers = nn.ModuleList(RelativeAttention(channels, heads) for _ in range(layers))
        self.norm_layers_1 = nn.ModuleList(Norm(channels) for _ in range(layers))
        self.ffn_layers = nn.ModuleList(FeedForward(channels) for _ in range(layers))
        self.norm_layers_2 = nn.ModuleList(Norm(channels) for _ in range(layers))

    def forward(self, x, mask):
        x = x * mask
        for attend, norm_1, feed, norm_2 in zip(self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2):
            x = norm_1(x + attend(x, mask))
            x = norm_2(x + feed(x, mask))
        return x * mask


class StyleAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.style_key = nn.Parameter(torch.zeros(1, 50, STYLE))
        self.attention1, self.attention2 = (Attention(TEXT, STYLE, 256, 2) for _ in range(2))
        self.norm = Norm(TEXT)

    def forward(self, x, style, mask):
        first = x + self.attention1(x, self.style_key, style, mask)
        return self.norm(x + self.attention2(first, self.style_key, style, mask)) * mask


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_embedder = nn.ModuleDict({"char_embedder": nn.Embedding(256, TEXT)})
        self.convnext = ConvStack(TEXT, (1, 1, 2, 2, 4, 4))
        self.attn_encoder = SelfAttention(TEXT)
        self.speech_prompted_text_encoder = StyleAttention()

    def forward(self, ids, style, mask):
        x = self.convnext(self.text_embedder["char_embedder"](ids).transpose(1, 2), mask)
        return self.speech_prompted_text_encoder(x + self.attn_encoder(x, mask), style, mask)


class TimeEncoder(nn.Module):
    # The model's own numbers: 10000 ** -(i / 31) as float32 rounds a few of them differently.
    FREQUENCIES = [float.fromhex(h) for h in (
        "0x1.000000p+0 0x1.7c65c4p-1 0x1.1a9f26p-1 0x1.a3f496p-2 0x1.380300p-2 0x1.cfa080p-3 0x1.587546p-3 0x1.ffd702p-4 "
        "0x1.7c4752p-4 0x1.1a8886p-4 0x1.a3d2fap-5 0x1.37ea06p-5 0x1.cf7b62p-6 0x1.5859b4p-6 0x1.ffae06p-7 0x1.7c28e0p-7 "
        "0x1.1a71e8p-7 0x1.a3b15ep-8 0x1.37d110p-8 0x1.cf564cp-9 0x1.583e28p-9 0x1.ff850ep-10 0x1.7c0a70p-10 0x1.1a5b4ap-10 "
        "0x1.a38fc4p-11 0x1.37b81ap-11 0x1.cf3134p-12 0x1.58228cp-12 0x1.ff5c1ap-13 0x1.7bec00p-13 0x1.1a44aep-13 "
        "0x1.a36e2cp-14").split()]

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(Linear(TIME, 256), nn.Mish(), Linear(256, TIME))
        self.register_buffer("frequencies", torch.tensor(self.FREQUENCIES), persistent=False)

    def forward(self, t):
        angle = 1000 * t[:, None] * self.frequencies
        return self.mlp(torch.cat([angle.sin(), angle.cos()], -1))


class AttentionBlock(nn.Module):
    def __init__(self, name, attention):
        super().__init__()
        self.name = name  # the checkpoint calls the text one "attn" and the style one "attention"
        self.add_module(name, attention)
        self.norm = Norm(HIDDEN)

    def forward(self, x, keys, values, mask, context_mask=None):
        return self.norm(x + self.get_submodule(self.name)(x, keys, values, mask, context_mask)) * mask


class Flow(nn.Module):
    """Which way each frame moves, from noise at t=0 to speech at t=1."""

    def __init__(self, blocks=4):
        super().__init__()
        self.tile = nn.Parameter(torch.zeros(1, 50, STYLE))  # the keys of the style
        self.proj_in = nn.ModuleDict({"net": nn.Conv1d(LATENT, HIDDEN, 1, bias=False)})
        self.time_encoder = TimeEncoder()
        self.main_blocks = nn.ModuleList(part for _ in range(blocks) for part in (
            ConvStack(HIDDEN, (1, 2, 4, 8)), nn.ModuleDict({"linear": Linear(TIME, HIDDEN)}), ConvStack(HIDDEN, (1,)),
            AttentionBlock("attn", Attention(HIDDEN, TEXT, 512, 8, rotary=True)), ConvStack(HIDDEN, (1,)),
            AttentionBlock("attention", Attention(HIDDEN, STYLE, 256, 2))))
        self.last_convnext = ConvStack(HIDDEN, (1, 1, 1, 1))
        self.proj_out = nn.ModuleDict({"net": nn.Conv1d(HIDDEN, LATENT, 1, bias=False)})

    def forward(self, latent, text, style, mask, text_mask, t):
        moment, text = self.time_encoder(t), text.transpose(1, 2)
        x = self.proj_in["net"](latent) * mask
        for i in range(0, len(self.main_blocks), 6):
            before, time, middle, words, after, voice = self.main_blocks[i:i + 6]
            x = middle((before(x, mask) + time["linear"](moment)[..., None]) * mask, mask)
            x = after(words(x, text, text, mask, text_mask), mask)
            x = voice(x, self.tile, style, mask)
        return self.proj_out["net"](self.last_convnext(x, mask)) * mask


class BlueV3Net(nn.Module):
    def __init__(self, checkpoint: dict):
        super().__init__()
        self.text_encoder, self.flow = TextEncoder(), Flow()
        self.text_encoder.load_state_dict(checkpoint["text_encoder"])
        # the positions stored with the weights are computed here
        self.flow.load_state_dict({k: v for k, v in checkpoint["vf_estimator"].items()
                                   if not k.endswith((".theta", ".increments"))})
        self.eval().requires_grad_(False)
