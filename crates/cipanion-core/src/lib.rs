pub mod error;
pub mod ggml;
pub mod gguf;
pub mod gguf_writer;
pub mod layout;
pub mod safetensors;

pub use error::{CoreError, Result};
pub use ggml::{GGML_MAX_DIMS, GgmlType};
pub use gguf::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GgufHeader, GgufIndex, MetadataValue, MetadataValueType,
    ParseOptions, TensorInfo, discover_gguf_shards, is_secondary_gguf_shard,
    parse_split_gguf_filename,
};
pub use gguf_writer::{GgufTensorSpec, GgufWriter};
pub use layout::{
    ArchSupportInfo, ArchSupportTier, LayerOffsetMap, LayerTensorRef, LayerTensorRole,
    ModelArchMeta, ModelLayout, classify_architecture_support, is_auxiliary_draft_arch,
};
pub use safetensors::{
    SafetensorsDtype, SafetensorsIndex, SafetensorsLayoutSummary, SafetensorsTensorInfo,
    classify_hf_tensor_role, parse_hf_config_json,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct GgufBuilder {
        buf: Vec<u8>,
    }

    impl GgufBuilder {
        fn new(version: u32, tensor_count: u64, kv_count: u64) -> Self {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&version.to_le_bytes());
            buf.extend_from_slice(&tensor_count.to_le_bytes());
            buf.extend_from_slice(&kv_count.to_le_bytes());
            Self { buf }
        }

        fn push_str(&mut self, s: &str) {
            self.buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            self.buf.extend_from_slice(s.as_bytes());
        }

        fn push_kv_str(&mut self, key: &str, val: &str) {
            self.push_str(key);
            self.buf
                .extend_from_slice(&(MetadataValueType::String as u32).to_le_bytes());
            self.push_str(val);
        }

        fn push_kv_u32(&mut self, key: &str, val: u32) {
            self.push_str(key);
            self.buf
                .extend_from_slice(&(MetadataValueType::U32 as u32).to_le_bytes());
            self.buf.extend_from_slice(&val.to_le_bytes());
        }

        fn push_kv_f32(&mut self, key: &str, val: f32) {
            self.push_str(key);
            self.buf
                .extend_from_slice(&(MetadataValueType::F32 as u32).to_le_bytes());
            self.buf.extend_from_slice(&val.to_le_bytes());
        }

        fn push_kv_str_array(&mut self, key: &str, items: &[String]) {
            self.push_str(key);
            self.buf
                .extend_from_slice(&(MetadataValueType::Array as u32).to_le_bytes());
            self.buf
                .extend_from_slice(&(MetadataValueType::String as u32).to_le_bytes());
            self.buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                self.push_str(item);
            }
        }

        fn push_tensor(&mut self, name: &str, dims: &[u64], dtype: GgmlType, rel_offset: u64) {
            self.push_str(name);
            self.buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                self.buf.extend_from_slice(&d.to_le_bytes());
            }
            self.buf.extend_from_slice(&(dtype as u32).to_le_bytes());
            self.buf.extend_from_slice(&rel_offset.to_le_bytes());
        }

        fn pad_to_alignment(&mut self, alignment: usize) {
            let rem = self.buf.len() % alignment;
            if rem != 0 {
                self.buf.resize(self.buf.len() + (alignment - rem), 0);
            }
        }
    }

    #[test]
    fn parses_metadata_and_aligned_tensor_offsets_without_loading_weights() {
        let mut b = GgufBuilder::new(3, 5, 6);
        b.push_kv_str("general.architecture", "llama");
        b.push_kv_str("general.name", "Llama-3-Test");
        b.push_kv_u32("general.alignment", 64);
        b.push_kv_u32("llama.block_count", 1);
        b.push_kv_u32("llama.context_length", 8192);
        b.push_kv_f32("llama.rope.freq_base", 500_000.0);

        // Compute expected byte sizes:
        // t0: token_embd.weight [256, 4] Q4_K -> 1024 elems = 4 blocks * 144 = 576 bytes
        // t1: blk.0.attn_norm.weight [256] F32 -> 256 * 4 = 1024 bytes
        // t2: blk.0.attn_q.weight [256, 256] Q4_K -> 65536 elems = 256 blocks * 144 = 36864 bytes
        // t3: blk.0.ffn_gate_inp.weight [256, 8] F32 -> 2048 * 4 = 8192 bytes
        // t4: blk.0.ffn_gate_exps.weight [256, 512, 8] IQ4_XS -> 1048576 elems = 4096 blocks * 136 = 557056 bytes
        let s0 = GgmlType::Q4_K.tensor_byte_size("t0", &[256, 4]).unwrap();
        let s1 = GgmlType::F32.tensor_byte_size("t1", &[256]).unwrap();
        let s2 = GgmlType::Q4_K.tensor_byte_size("t2", &[256, 256]).unwrap();
        let s3 = GgmlType::F32.tensor_byte_size("t3", &[256, 8]).unwrap();
        let s4 = GgmlType::IQ4_XS
            .tensor_byte_size("t4", &[256, 512, 8])
            .unwrap();

        assert_eq!(s0, 576);
        assert_eq!(s1, 1024);
        assert_eq!(s2, 36_864);
        assert_eq!(s3, 8192);
        assert_eq!(s4, 557_056);

        let r0 = 0u64;
        let r1 = (r0 + s0).next_multiple_of(64);
        let r2 = (r1 + s1).next_multiple_of(64);
        let r3 = (r2 + s2).next_multiple_of(64);
        let r4 = (r3 + s3).next_multiple_of(64);
        let total_data_bytes = r4 + s4;

        b.push_tensor("token_embd.weight", &[256, 4], GgmlType::Q4_K, r0);
        b.push_tensor("blk.0.attn_norm.weight", &[256], GgmlType::F32, r1);
        b.push_tensor("blk.0.attn_q.weight", &[256, 256], GgmlType::Q4_K, r2);
        b.push_tensor("blk.0.ffn_gate_inp.weight", &[256, 8], GgmlType::F32, r3);
        b.push_tensor(
            "blk.0.ffn_gate_exps.weight",
            &[256, 512, 8],
            GgmlType::IQ4_XS,
            r4,
        );

        b.pad_to_alignment(64);
        let expected_data_offset = b.buf.len() as u64;
        // Append fake weight payload filled with 0xAB (never read by parser).
        b.buf
            .resize(b.buf.len() + total_data_bytes as usize, 0xAB);

        let file_len = b.buf.len() as u64;
        let mut cursor = Cursor::new(&b.buf);
        let index =
            GgufIndex::from_reader(&mut cursor, Some(file_len), &ParseOptions::default()).unwrap();

        assert_eq!(index.header.version, 3);
        assert_eq!(index.alignment, 64);
        assert_eq!(index.tensor_data_offset, expected_data_offset);
        // Cursor must stop at the end of the tensor table, before padding & weights.
        assert!(cursor.position() <= expected_data_offset);

        let q = index.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(q.abs_offset, expected_data_offset + r2);
        assert_eq!(q.byte_size, 36_864);
        assert_eq!(q.shape(), &[256, 256]);

        let layout = ModelLayout::from_gguf(&index);
        assert_eq!(layout.arch.architecture, "llama");
        assert_eq!(layout.arch.block_count, Some(1));
        assert_eq!(layout.global_tensor_indices.len(), 1);
        assert_eq!(layout.layers.len(), 1);
        assert!(layout.layers[0].has_moe_experts());
        assert_eq!(layout.layers[0].non_expert_bytes, s1 + s2 + s3);
        assert_eq!(layout.layers[0].moe_expert_bytes, s4);
        assert_eq!(layout.max_layer_bytes, s1 + s2 + s3 + s4);
    }

    #[test]
    fn skips_large_tokenizer_array_in_bounded_mode_and_supports_lazy_read() {
        let tokens: Vec<String> = (0..5000).map(|i| format!("tok_{i}")).collect();
        let mut b = GgufBuilder::new(3, 1, 2);
        b.push_kv_str("general.architecture", "qwen2");
        b.push_kv_str_array("tokenizer.ggml.tokens", &tokens);
        b.push_tensor("token_embd.weight", &[32, 4], GgmlType::Q8_0, 0);
        b.pad_to_alignment(32);
        let weight_bytes = GgmlType::Q8_0
            .tensor_byte_size("token_embd.weight", &[32, 4])
            .unwrap();
        b.buf.resize(b.buf.len() + weight_bytes as usize, 0);

        let file_len = b.buf.len() as u64;
        let mut cursor = Cursor::new(&b.buf);
        let opts = ParseOptions {
            max_array_inline_elems: 64,
            ..ParseOptions::default()
        };
        let index = GgufIndex::from_reader(&mut cursor, Some(file_len), &opts).unwrap();

        match index.metadata("tokenizer.ggml.tokens").unwrap() {
            MetadataValue::SkippedArray {
                elem_type, len, ..
            } => {
                assert_eq!(*elem_type, MetadataValueType::String);
                assert_eq!(*len, 5000);
            }
            other => panic!("expected SkippedArray, got {other:?}"),
        }

        let loaded = index
            .read_string_array(&mut cursor, "tokenizer.ggml.tokens", opts.max_string_bytes)
            .unwrap()
            .unwrap();
        assert_eq!(loaded.len(), 5000);
        assert_eq!(loaded[4999], "tok_4999");
    }

    #[test]
    fn rejects_invalid_magic_and_out_of_bounds_tensors() {
        let bad_magic = b"NOPE\x03\x00\x00\x00";
        let mut cursor = Cursor::new(bad_magic);
        let err = GgufIndex::from_reader(&mut cursor, None, &ParseOptions::default()).unwrap_err();
        assert!(matches!(err, CoreError::InvalidMagic([b'N', b'O', b'P', b'E'])));

        // Truncated weight file -> InvalidTensorBounds
        let mut b = GgufBuilder::new(2, 1, 0);
        b.push_tensor("blk.0.attn_q.weight", &[256, 4], GgmlType::Q4_K, 0);
        b.pad_to_alignment(32);
        // Intentionally omit weight bytes!
        let file_len = b.buf.len() as u64;
        let mut cursor = Cursor::new(&b.buf);
        let err = GgufIndex::from_reader(&mut cursor, Some(file_len), &ParseOptions::default())
            .unwrap_err();
        assert!(matches!(err, CoreError::InvalidTensorBounds { .. }));
    }

    #[test]
    fn parses_real_file_via_bufreader_without_reading_weights() {
        let mut b = GgufBuilder::new(3, 1, 1);
        b.push_kv_str("general.architecture", "llama");
        b.push_tensor("blk.0.attn_v.weight", &[32, 8], GgmlType::Q4_0, 0);
        b.pad_to_alignment(32);
        let bytes = GgmlType::Q4_0
            .tensor_byte_size("blk.0.attn_v.weight", &[32, 8])
            .unwrap();
        b.buf.resize(b.buf.len() + bytes as usize, 0x55);

        let tmp = std::env::temp_dir().join("cipanion_phase1_test.gguf");
        std::fs::write(&tmp, &b.buf).unwrap();

        let index = GgufIndex::from_file(&tmp, &ParseOptions::default()).unwrap();
        let t = index.tensor("blk.0.attn_v.weight").unwrap();
        assert_eq!(t.byte_size, 144); // 256 / 32 * 18 = 144
        assert_eq!(t.abs_offset + t.byte_size, b.buf.len() as u64);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn parses_multi_shard_split_gguf_from_any_shard_and_merges_tensors() {
        let dir = std::env::temp_dir().join(format!(
            "cipanion_split_gguf_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let p1 = dir.join("Llama-70B-Q4-00001-of-00002.gguf");
        let p2 = dir.join("Llama-70B-Q4-00002-of-00002.gguf");

        let s_emb = GgmlType::F32.tensor_byte_size("token_embd.weight", &[32, 4]).unwrap();
        let s_l0 = GgmlType::Q4_0.tensor_byte_size("blk.0.attn_q.weight", &[32, 4]).unwrap();
        let s_l1 = GgmlType::Q4_0.tensor_byte_size("blk.1.attn_q.weight", &[32, 4]).unwrap();

        // Shard 1: global metadata + token_embd + blk.0
        let mut b1 = GgufBuilder::new(3, 2, 4);
        b1.push_kv_str("general.architecture", "llama");
        b1.push_kv_str("general.name", "Llama-70B-Split-Test");
        b1.push_kv_u32("llama.block_count", 2);
        b1.push_kv_u32("split.count", 2);
        let off_l0 = s_emb.next_multiple_of(32);
        b1.push_tensor("token_embd.weight", &[32, 4], GgmlType::F32, 0);
        b1.push_tensor("blk.0.attn_q.weight", &[32, 4], GgmlType::Q4_0, off_l0);
        b1.pad_to_alignment(32);
        let d1_start = b1.buf.len();
        b1.buf.resize(d1_start + (off_l0 + s_l0) as usize, 0x11);

        // Shard 2: blk.1 tensor
        let mut b2 = GgufBuilder::new(3, 1, 1);
        b2.push_kv_u32("split.no", 1);
        b2.push_tensor("blk.1.attn_q.weight", &[32, 4], GgmlType::Q4_0, 0);
        b2.pad_to_alignment(32);
        b2.buf.resize(b2.buf.len() + s_l1 as usize, 0x22);

        std::fs::write(&p1, &b1.buf).unwrap();
        std::fs::write(&p2, &b2.buf).unwrap();

        assert!(!is_secondary_gguf_shard(&p1));
        assert!(is_secondary_gguf_shard(&p2));

        // Loading from shard 1 OR shard 2 must discover both shards and merge all 3 tensors!
        for entry in [&p1, &p2] {
            let idx = GgufIndex::from_file(entry, &ParseOptions::default()).unwrap();
            assert!(idx.is_split());
            assert_eq!(idx.shard_count(), 2);
            assert_eq!(idx.tensors.len(), 3);
            assert_eq!(idx.file_size, Some((b1.buf.len() + b2.buf.len()) as u64));
            assert_eq!(idx.tensor("token_embd.weight").unwrap().shard_index, 0);
            assert_eq!(idx.tensor("blk.0.attn_q.weight").unwrap().shard_index, 0);
            assert_eq!(idx.tensor("blk.1.attn_q.weight").unwrap().shard_index, 1);

            let layout = ModelLayout::from_gguf(&idx);
            assert_eq!(layout.layers.len(), 2);
            assert_eq!(layout.arch.model_name.as_deref(), Some("Llama-70B-Split-Test"));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gemma3_classifies_four_block_norms_and_alternating_sliding_window() {
        assert_eq!(
            LayerTensorRole::classify("attn_norm.weight"),
            LayerTensorRole::AttnNorm
        );
        assert_eq!(
            LayerTensorRole::classify("post_attention_norm.weight"),
            LayerTensorRole::AttnPostNorm
        );
        assert_eq!(
            LayerTensorRole::classify("attn_post_norm.weight"),
            LayerTensorRole::AttnPostNorm
        );
        assert_eq!(
            LayerTensorRole::classify("ffn_norm.weight"),
            LayerTensorRole::FfnNorm
        );
        assert_eq!(
            LayerTensorRole::classify("post_ffw_norm.weight"),
            LayerTensorRole::FfnPostNorm
        );

        let arch = ModelArchMeta {
            architecture: "gemma3".to_owned(),
            sliding_window: Some(512),
            rope_freq_base: Some(1_000_000.0),
            ..ModelArchMeta::default()
        };
        assert_eq!(arch.layer_sliding_window(0), Some(512));
        assert_eq!(arch.layer_sliding_window(4), Some(512));
        assert_eq!(arch.layer_sliding_window(5), None);
        assert_eq!(arch.layer_sliding_window(11), None);
        assert_eq!(arch.layer_sliding_window(16), Some(512));
        assert_eq!(arch.layer_sliding_window(17), None);
        assert_eq!(arch.layer_rope_freq_base(0), 10_000.0);
        assert_eq!(arch.layer_rope_freq_base(5), 1_000_000.0);

        let yarn_arch = ModelArchMeta {
            architecture: "qwen2".to_owned(),
            context_length: Some(32_768),
            rope_freq_scale: Some(4.0),
            rope_scaling_type: Some("yarn".to_owned()),
            rope_orig_ctx_len: Some(8192),
            rope_yarn_ext_factor: Some(1.0),
            rope_yarn_attn_factor: Some(1.0),
            rope_yarn_beta_fast: Some(32.0),
            rope_yarn_beta_slow: Some(1.0),
            attn_scale: Some(0.0625),
            ..ModelArchMeta::default()
        };
        assert!(yarn_arch.has_yarn_rope());
        assert!((yarn_arch.effective_attn_scale(128) - 0.0625).abs() < 1e-6);

        let default_scale_arch = ModelArchMeta::default();
        assert!(!default_scale_arch.has_yarn_rope());
        assert!((default_scale_arch.effective_attn_scale(64) - 0.125).abs() < 1e-6);
    }

    #[test]
    fn classifies_supported_experimental_and_unsupported_architectures() {
        assert_eq!(
            classify_architecture_support("qwen35").tier,
            ArchSupportTier::Supported
        );
        assert_eq!(
            classify_architecture_support("gemma4").tier,
            ArchSupportTier::Supported
        );
        assert_eq!(
            classify_architecture_support("mamba2").tier,
            ArchSupportTier::Supported
        );
        assert_eq!(
            classify_architecture_support("inkling2_loop").tier,
            ArchSupportTier::Supported
        );
        assert_eq!(
            classify_architecture_support("qwen4exp").tier,
            ArchSupportTier::Supported
        );
        assert_eq!(
            classify_architecture_support("deepseek41").tier,
            ArchSupportTier::Supported
        );
        assert_eq!(
            classify_architecture_support("glm5-next").tier,
            ArchSupportTier::Supported
        );
        assert_eq!(
            classify_architecture_support("qwen9exp").tier,
            ArchSupportTier::RequiresEngineUpdate
        );
        assert_eq!(
            classify_architecture_support("deepseek9").tier,
            ArchSupportTier::RequiresEngineUpdate
        );
        assert_eq!(
            classify_architecture_support("qwen_image21").tier,
            ArchSupportTier::RequiresEngineUpdate
        );
        assert_eq!(
            classify_architecture_support("mamba").tier,
            ArchSupportTier::RequiresEngineUpdate
        );
        assert_eq!(
            classify_architecture_support("").tier,
            ArchSupportTier::Experimental
        );
        assert!(is_auxiliary_draft_arch("dflash"));
        assert!(is_auxiliary_draft_arch("EAGLE3"));
        assert!(!is_auxiliary_draft_arch("gemma4"));
        assert!(!is_auxiliary_draft_arch("qwen35"));
        assert_eq!(
            classify_architecture_support("dflash").tier,
            ArchSupportTier::RequiresEngineUpdate
        );
        let dflash_meta = ModelArchMeta {
            architecture: "dflash".to_owned(),
            causal_attn: Some(false),
            ..ModelArchMeta::default()
        };
        assert!(!dflash_meta.is_bidirectional_embedding());
    }
}
