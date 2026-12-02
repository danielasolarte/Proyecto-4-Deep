"""
Proyecto 4 - Punto 1: Comparación arquitectónica y conteo de parámetros (ENCO vs. FLAN-T5).

Uso:
    python punto1_parametros.py              # ENCO + FLAN-T5-large (descarga ~3 GB la primera vez)
    python punto1_parametros.py --solo-enco  # solo el modelo ENCO (no descarga nada)

Requisitos: torch, transformers, sentencepiece.
El archivo mini_bert_subtitulos.pth debe estar en la misma carpeta que este script.
"""

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

CARPETA = Path(__file__).resolve().parent
CHECKPOINT_ENCO = CARPETA / "mini_bert_subtitulos.pth"


# ---------------------------------------------------------------------------
# Arquitectura ENCO (copiada del cuadernillo Laboratorio4_1_completarSoloEncoder)
# ---------------------------------------------------------------------------
def crear_positional_encoding(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    for pos in range(max_len):
        for i in range(d_model):
            frecuencia = 10000 ** (2 * (i // 2) / d_model)
            pe[pos, i] = math.sin(pos / frecuencia) if i % 2 == 0 else math.cos(pos / frecuencia)
    return pe


class ENCO(nn.Module):
    def __init__(self, vocab_size, max_len=8, d_model=64, n_heads=4, n_layers=2, ff_dim=256, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.register_buffer("positional_encoding", crear_positional_encoding(max_len, d_model))
        capa = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(capa, num_layers=n_layers)
        self.classifier = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x) + self.positional_encoding.unsqueeze(0)
        return self.classifier(self.encoder(x))


def contar(modulo_o_parametros):
    params = modulo_o_parametros.parameters() if isinstance(modulo_o_parametros, nn.Module) else modulo_o_parametros
    return sum(p.numel() for p in params)


def linea(texto=""):
    print(texto)


# ---------------------------------------------------------------------------
# ENCO
# ---------------------------------------------------------------------------
def analizar_enco():
    ck = torch.load(CHECKPOINT_ENCO, map_location="cpu", weights_only=False)
    model = ENCO(
        vocab_size=ck["vocab_size"], max_len=ck["max_len"], d_model=ck["d_model"],
        n_heads=ck["n_heads"], n_layers=ck["n_layers"], ff_dim=ck["ff_dim"],
    )
    model.load_state_dict(ck["model_state_dict"])

    d_model, n_heads = ck["d_model"], ck["n_heads"]
    capa0 = model.encoder.layers[0]
    att = capa0.self_attn

    linea("=" * 72)
    linea("MODELO ENCO (solo encoder, Masked Language Modeling en español)")
    linea("=" * 72)
    linea(f"Parámetros totales: {contar(model):,}")
    linea(f"  Embedding ({ck['vocab_size']} x {d_model}): {contar(model.embedding):,}")
    for i, capa in enumerate(model.encoder.layers):
        linea(f"  Capa encoder {i}: {contar(capa):,}")
        linea(f"     self-attention (in_proj + out_proj): {contar(capa.self_attn):,}")
        linea(f"     feed forward (linear1 + linear2):    {contar(capa.linear1) + contar(capa.linear2):,}")
        linea(f"     LayerNorm (norm1 + norm2):          {contar(capa.norm1) + contar(capa.norm2):,}")
    linea(f"  Clasificador ({d_model} -> {ck['vocab_size']}): {contar(model.classifier):,}")
    linea(f"  Codificación posicional sinusoidal: buffer fijo {tuple(model.positional_encoding.shape)}, "
          f"no es parámetro entrenable")
    linea()
    linea(f"Dimensión del embedding (d_model): {d_model}")
    linea(f"Cabezas de atención: {n_heads} | dimensión por cabeza: {d_model // n_heads}")
    linea(f"in_proj_weight (Wq, Wk, Wv concatenadas): {tuple(att.in_proj_weight.shape)}")
    linea(f"  Wq, Wk, Wv por separado: ({d_model}, {d_model}) cada una; por cabeza: ({d_model // n_heads}, {d_model})")
    linea(f"out_proj (Wo): {tuple(att.out_proj.weight.shape)}")
    linea(f"Feed forward: linear1 {tuple(capa0.linear1.weight.shape)} -> activación "
          f"{capa0.activation.__name__ if hasattr(capa0.activation, '__name__') else capa0.activation} "
          f"-> linear2 {tuple(capa0.linear2.weight.shape)} (con sesgos)")
    linea(f"Normalización: LayerNorm, norm_first={capa0.norm_first} (post-norm)")
    linea(f"Mejor accuracy registrada en el checkpoint: {ck['best_accuracy']}")
    linea()


# ---------------------------------------------------------------------------
# FLAN-T5-large
# ---------------------------------------------------------------------------
def analizar_flan_t5(nombre="google/flan-t5-large"):
    from transformers import T5ForConditionalGeneration

    model = T5ForConditionalGeneration.from_pretrained(nombre)
    cfg = model.config

    emb = model.shared.weight.numel()
    enc = sum(p.numel() for n, p in model.encoder.named_parameters() if "embed_tokens" not in n)
    dec = sum(p.numel() for n, p in model.decoder.named_parameters() if "embed_tokens" not in n)
    lm_compartida = model.lm_head.weight is model.shared.weight
    total = contar(model)

    bloque_enc = model.encoder.block[1]
    bloque_dec = model.decoder.block[1]
    sa = model.encoder.block[0].layer[0].SelfAttention
    ff = model.encoder.block[0].layer[1].DenseReluDense

    linea("=" * 72)
    linea(f"MODELO {nombre} (encoder-decoder, ajustado por instrucciones)")
    linea("=" * 72)
    linea(f"Parámetros totales: {total:,}")
    linea(f"  Embedding compartido ({cfg.vocab_size} x {cfg.d_model}): {emb:,}")
    linea(f"  Encoder ({cfg.num_layers} bloques + RMSNorm final): {enc:,}")
    linea(f"     por bloque: {contar(bloque_enc):,}, cada subcapa incluye su RMSNorm "
          f"(self-attention {contar(bloque_enc.layer[0]):,}; feed forward {contar(bloque_enc.layer[1]):,})")
    linea(f"  Decoder ({cfg.num_decoder_layers} bloques + RMSNorm final): {dec:,}")
    linea(f"     por bloque: {contar(bloque_dec):,}, cada subcapa incluye su RMSNorm (self-attention enmascarada {contar(bloque_dec.layer[0]):,}; "
          f"cross-attention {contar(bloque_dec.layer[1]):,}; feed forward {contar(bloque_dec.layer[2]):,})")
    linea(f"  Sesgo de posición relativa ({cfg.relative_attention_num_buckets} buckets x {cfg.num_heads} cabezas), "
          f"solo en el bloque 0 de encoder y decoder: "
          f"{sa.relative_attention_bias.weight.numel():,} cada uno")
    linea(f"  lm_head ({cfg.d_model} -> {cfg.vocab_size}): {model.lm_head.weight.numel():,} | "
          f"comparte pesos con el embedding: {lm_compartida}")
    linea()
    linea(f"Dimensión del embedding (d_model): {cfg.d_model}")
    linea(f"Cabezas de atención: {cfg.num_heads} | dimensión por cabeza (d_kv): {cfg.d_kv}")
    linea(f"Encoder self-attention: Wq {tuple(sa.q.weight.shape)}, Wk {tuple(sa.k.weight.shape)}, "
          f"Wv {tuple(sa.v.weight.shape)}, Wo {tuple(sa.o.weight.shape)} (sin sesgos)")
    d0 = model.decoder.block[0]
    linea(f"Decoder self-attention enmascarada: Wq {tuple(d0.layer[0].SelfAttention.q.weight.shape)} (idem K, V, O)")
    linea(f"Cross-attention: Wq {tuple(d0.layer[1].EncDecAttention.q.weight.shape)} (idem K, V, O)")
    linea(f"Feed forward ({cfg.feed_forward_proj}): wi_0 {tuple(ff.wi_0.weight.shape)}, "
          f"wi_1 {tuple(ff.wi_1.weight.shape)}, wo {tuple(ff.wo.weight.shape)} (sin sesgos)")
    linea("Normalización: RMSNorm (T5LayerNorm) aplicada antes de cada subcapa (pre-norm)")
    linea()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solo-enco", action="store_true", help="No cargar FLAN-T5")
    args = parser.parse_args()

    analizar_enco()
    if not args.solo_enco:
        analizar_flan_t5()
