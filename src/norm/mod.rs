//! UTN #57 / GB/T 25914-2023 传统蒙古文字形引擎。
//!
//! 源自 Satsrag Borzood 的 [mongol-norm](https://github.com/Satsrag/mongol-norm)
//! v0.5.0（提交 `72b282d`，MIT 许可证），字形规则移植自 `mongfontbuilder`（MIT 许可证）。
//! 许可证全文见同目录 `LICENSE-MIT` 与 `NOTICE`。
//!
//! * [`Shaper::shape`]：将文本转为规范化后的书写单元序列。
//! * [`Shaper::same_shape`]：判定两段编码的渲染字形是否相同。
//! * [`Shaper::normalize`] / [`Shaper::normalize_text`]：输出按字形固定 `FVS` 的规范 Unicode。
//! * [`Shaper::trace`]：输出逐条规则的条件迁移轨迹。

#![deny(missing_docs)]

mod controls;
mod duplicates;
mod error;
#[allow(clippy::all)]
mod generated;
mod normalize;
mod redundant_zwj;
mod redundant_zwnj;
mod rules;
mod shaper;
mod tables;
mod token;
mod unicode;
mod written_units;

pub use error::Error;
pub use generated::enums::{Alias, Condition, WrittenUnit};
pub use shaper::{ConditionChange, RuleTransition, ShapeTrace, Shaper, TokenDetail};
pub use tables::{Fvs, Locale, Position, UnitPosition};
pub use unicode::{is_mongolian_letter, is_mongolian_word_char};
pub use written_units::{PositionedWrittenUnit, MAX_POSITIONED_RECORDS};

/// 并入的上游 mongol-norm 版本号。
pub const UPSTREAM_VERSION: &str = "0.5.0";
