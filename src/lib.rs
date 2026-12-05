#![forbid(unsafe_code)]
//! 传统蒙古文（回鹘式蒙古文 / Hudum）正字法恢复、词典与构词核验、输入预测及同形异码评测库。
//!
//! 核心架构由四部分组成：
//! 1. 基于 UTN #57 / GB/T 25914-2023（`mongol-norm`）的书写单元字形等价计算与自由变体选择符槽位投影；
//! 2. 传统蒙古文元音和谐律、半元音/元音位置规则及格附加成分音变链（Poppe §§32–34, §§224, §§281–309）；
//! 3. 前缀压缩词表、西里尔交叉核实词干与派生/屈折词根回查；
//! 4. 原生纯 Rust 实现的 LightGBM 梯度提升决策树集成推理（音位配列分类与上下文同形词重排）。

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

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
