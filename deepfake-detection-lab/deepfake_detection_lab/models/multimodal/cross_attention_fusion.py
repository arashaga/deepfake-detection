from __future__ import annotations


class CrossAttentionFusion:
    """Educational PyTorch fusion block for audio and visual embeddings."""

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1):
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise ImportError("Install torch before using CrossAttentionFusion.") from exc

        class _FusionModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.audio_to_video = nn.MultiheadAttention(
                    embed_dim, num_heads, dropout=dropout, batch_first=True
                )
                self.video_to_audio = nn.MultiheadAttention(
                    embed_dim, num_heads, dropout=dropout, batch_first=True
                )
                self.norm = nn.LayerNorm(embed_dim * 2)
                self.head = nn.Sequential(
                    nn.Linear(embed_dim * 2, embed_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(embed_dim, 1),
                )

            def forward(self, audio_tokens, video_tokens):
                attended_audio, _ = self.audio_to_video(audio_tokens, video_tokens, video_tokens)
                attended_video, _ = self.video_to_audio(video_tokens, audio_tokens, audio_tokens)
                pooled = torch.cat(
                    [attended_audio.mean(dim=1), attended_video.mean(dim=1)], dim=-1
                )
                return self.head(self.norm(pooled)).squeeze(-1)

        self.module = _FusionModule()

    def __call__(self, audio_tokens, video_tokens):
        return self.module(audio_tokens, video_tokens)
