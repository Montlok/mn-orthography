#![forbid(unsafe_code)]
//! 传统蒙古文文本修复、正字法规范化、形态分析、词法核验与输入预测库。
//!
//! - [`encoding`]：蒙科立私有区与 Unicode 双向转换及编码识别；
//! - [`norm`]：UTN #57 / GB/T 25914-2023 书写单元字形引擎；
//! - [`shaping`]：字形等价键与变体选择符原位投影；
//! - [`rules`]：元音和谐律、半元音与元音分布规则及格附加成分音变；
//! - [`morph`]：词缀语法后缀自动机、词干词典与写法归一表；
//! - [`grammar`]：形式约束语法引擎、配价代数与句法诊断；
//! - [`model`]：前缀压缩词表、西里尔核实词干与正字法引擎；
//! - [`lgbm`]：LightGBM 决策树推理器；
//! - [`robust`]：`fix` 六步文本修复。

pub mod encoding;
pub mod grammar;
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

pub use grammar::{GrammarIssue, GrammarReport, GrammarRule, GrammarSeverity, ValencyKind};
pub use model::{
    CheckStatus, Engine, EngineMode, HomographInfo, PredictionItem, PredictionKind, VocabEntry,
    WordCheck, WordEdit,
};
pub use translit::{from_latin, tr};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
