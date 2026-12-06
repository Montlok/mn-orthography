#![forbid(unsafe_code)]
//! 传统蒙古文（回鹘式蒙古文 / Hudum）文本修复、正字法恢复、词法核验与输入预测库。
//!
//! 模块划分：
//! - [`encoding`]：蒙科立 PUA ↔ Unicode 双向转换与编码识别（并入自 `mn-encoding`）；
//! - [`norm`]：UTN #57 / GB/T 25914-2023 书写单元字形引擎（并入自 `mongol-norm`，MIT）；
//! - [`shaping`]：字形等价键与自由变体选择符原位槽位投影；
//! - [`rules`]：元音和谐律、半元音/元音位置规则与格附加成分音变链（Poppe §§32–34, §§224, §§281–309）；
//! - [`model`]：前缀压缩词表、西里尔交叉核实词干、后缀剥离回查与正字法引擎；
//! - [`lgbm`]：LightGBM 树模型推理器（音位配列分类、语境同形词重排、拼写候选重排）；
//! - [`robust`]：`fix` 修复流水线（编码转换、控制符清理、分隔符统一、同形恢复与拼写纠错）；
//! - [`morph`]：显性词缀语法编译的后缀自动机，以及由语料推断词干词典的归纳器。

pub mod encoding;
pub mod lgbm;
pub mod metrics;
pub mod model;
pub mod morph;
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
