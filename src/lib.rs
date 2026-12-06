#![forbid(unsafe_code)]
//! 传统蒙古文（回鹘式蒙古文 / Hudum）一站式文本修复库：编码转换、UTN #57 字形引擎、
//! 正字法恢复、拼写纠错、词典与构词核验、输入预测及同形异码评测。
//!
//! 模块结构：
//! - [`encoding`]：蒙科立 PUA ↔ Unicode 转换与编码检测（并入自 mn-encoding）；
//! - [`norm`]：UTN #57 / GB/T 25914—2023 书写单元字形引擎（并入自 mongol-norm，MIT）；
//! - [`shaping`]：字形等价键与自由变体选择符槽位投影；
//! - [`rules`]：元音和谐律、半元音/元音位置规则及格附加成分音变链（Poppe §§32–34, §§224, §§281–309）；
//! - [`model`]：前缀压缩词表、西里尔交叉核实词干、派生/屈折词根回查与正字法引擎；
//! - [`lgbm`]：原生纯 Rust LightGBM 推理（音位配列分类、上下文同形词重排、拼写候选重排）；
//! - [`robust`]：`fix` 鲁棒修复流水线（编码 → 零宽杂质 → 分隔符 → 冗余控制符 → 同形码位 → 拼写）。

pub mod encoding;
pub mod lgbm;
pub mod metrics;
pub mod model;
pub mod norm;
pub mod robust;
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
