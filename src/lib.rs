#![forbid(unsafe_code)]
//! Traditional Mongolian (Hudum) orthography restoration, dictionary checking,
//! input prediction, and look-alike benchmark evaluation.
//!
//! Combines UTN #57 / GB/T 25914-2023 visual-shape equivalence (`mongol-norm`),
//! Poppe phonological harmony and suffix allomorph rules, morphological root decomposition,
//! and native pure-Rust LightGBM tree-ensemble inference.

pub mod lgbm;
pub mod metrics;
pub mod model;
pub mod rules;
pub mod shaping;
pub mod table;
pub mod translit;

pub use model::{
    CheckStatus, Engine, EngineMode, HomographInfo, PredictionItem, PredictionKind, VocabEntry,
    WordCheck, WordEdit,
};
pub use translit::{from_latin, tr};
