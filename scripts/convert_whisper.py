from safetensors.torch import load_file
import torch
import re

def convert_hf_to_whisper_keys(hf_state_dict):
    """Convert HuggingFace Whisper parameter names to OpenAI Whisper format"""
    whisper_state_dict = {}

    for key, value in hf_state_dict.items():
        new_key = key

        # Remove 'model.' prefix if present
        if new_key.startswith('model.'):
            new_key = new_key[6:]

        # Handle encoder mappings
        if new_key.startswith('encoder.'):
            # Fix the missing mappings from your error:
            new_key = new_key.replace('encoder.embed_positions.weight', 'encoder.positional_embedding')
            new_key = new_key.replace('encoder.layer_norm.weight', 'encoder.ln_post.weight')
            new_key = new_key.replace('encoder.layer_norm.bias', 'encoder.ln_post.bias')

            # encoder.layers.X -> encoder.blocks.X
            new_key = new_key.replace('encoder.layers.', 'encoder.blocks.')

            # Attention mappings
            new_key = new_key.replace('.self_attn.q_proj.', '.attn.query.')
            new_key = new_key.replace('.self_attn.k_proj.', '.attn.key.')
            new_key = new_key.replace('.self_attn.v_proj.', '.attn.value.')
            new_key = new_key.replace('.self_attn.out_proj.', '.attn.out.')
            new_key = new_key.replace('.self_attn_layer_norm.', '.attn_ln.')

            # MLP mappings
            new_key = new_key.replace('.fc1.', '.mlp.0.')
            new_key = new_key.replace('.fc2.', '.mlp.2.')
            new_key = new_key.replace('.final_layer_norm.', '.mlp_ln.')

        # Handle decoder mappings
        elif new_key.startswith('decoder.'):
            # decoder.layers.X -> decoder.blocks.X
            new_key = new_key.replace('decoder.layers.', 'decoder.blocks.')

            # Self-attention mappings
            new_key = new_key.replace('.self_attn.q_proj.', '.attn.query.')
            new_key = new_key.replace('.self_attn.k_proj.', '.attn.key.')
            new_key = new_key.replace('.self_attn.v_proj.', '.attn.value.')
            new_key = new_key.replace('.self_attn.out_proj.', '.attn.out.')
            new_key = new_key.replace('.self_attn_layer_norm.', '.attn_ln.')

            # Cross-attention mappings
            new_key = new_key.replace('.encoder_attn.q_proj.', '.cross_attn.query.')
            new_key = new_key.replace('.encoder_attn.k_proj.', '.cross_attn.key.')
            new_key = new_key.replace('.encoder_attn.v_proj.', '.cross_attn.value.')
            new_key = new_key.replace('.encoder_attn.out_proj.', '.cross_attn.out.')
            new_key = new_key.replace('.encoder_attn_layer_norm.', '.cross_attn_ln.')

            # MLP mappings
            new_key = new_key.replace('.fc1.', '.mlp.0.')
            new_key = new_key.replace('.fc2.', '.mlp.2.')
            new_key = new_key.replace('.final_layer_norm.', '.mlp_ln.')

            # Token embeddings and layer norm
            new_key = new_key.replace('decoder.embed_tokens.weight', 'decoder.token_embedding.weight')
            new_key = new_key.replace('decoder.embed_positions.weight', 'decoder.positional_embedding')
            new_key = new_key.replace('decoder.layer_norm.', 'decoder.ln.')

        # Handle proj_out (final projection) - this might be separate
        if 'proj_out' in new_key:
            new_key = new_key.replace('proj_out.weight', 'decoder.token_embedding.weight')

        whisper_state_dict[new_key] = value

    return whisper_state_dict

# Load safetensors
hf_state_dict = load_file("/cluster/tufts/tuftsai/models/openai_whisper-large-v3-turbo/model.safetensors")
whisper_state_dict = convert_hf_to_whisper_keys(hf_state_dict)

state_dict = {
    "model_state_dict": whisper_state_dict,
    "dims": {
        "n_mels": 128,           # num_mel_bins
        "n_audio_ctx": 1500,     # max_source_positions
        "n_audio_state": 1280,   # d_model
        "n_audio_head": 20,      # encoder_attention_heads
        "n_audio_layer": 32,     # encoder_layers
        "n_vocab": 51866,        # vocab_size
        "n_text_ctx": 448,       # max_target_positions
        "n_text_state": 1280,    # d_model (same as audio)
        "n_text_head": 20,       # decoder_attention_heads
        "n_text_layer": 4        # decoder_layers
    }
}

# Save in format Whisper can load
torch.save(state_dict, "/cluster/tufts/tuftsai/models/whisper_compatible.pt")
