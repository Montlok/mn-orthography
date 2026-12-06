//! UTN #57 / GB/T 25914-2023 传统蒙古文字形引擎（并入自 `mongol-norm`）。
//!
//! 本模块源自 Satsrag Borzood 的 [mongol-norm](https://github.com/Satsrag/mongol-norm)
//! v0.5.0（提交 `72b282d`，MIT License），字形规则移植自 `mongfontbuilder`（MIT License）。
//! 版权声明与许可证全文见同目录 `LICENSE-MIT` 与 `NOTICE`。
//!
//! `shaping`、`robust` 与 `model` 直接调用 [`Shaper`] 计算书写单元序列、判定字形一致并精简控制符：
//!
//! * [`Shaper::shape`]：文本转书写单元序列（展开重复字形 E1–E9 后规范控制符：
//!   剔除多余 `ZWJ`/`ZWNJ`，合并相邻同类 `ZWJ`/`ZWNJ`/`MVS`，保留 `Nirugu`）。
//! * [`Shaper::same_shape`]：判定两段编码渲染字形是否一致。
//! * [`Shaper::normalize`] / [`Shaper::normalize_text`]：输出按字形固定 `FVS` 的规范 Unicode。
//! * [`Shaper::trace`]：输出逐条规则的条件迁移轨迹。
//!
//! 在内置规则表范围内，`shape(x) == shape(y)` 蕴含 `normalize(x) == normalize(y)`，
//! 且 `shape(normalize(x)) == shape(x)`。生成表位于 `generated/`，源 JSON 位于 `data/norm/`。

#![deny(missing_docs)]

mod controls;
mod duplicates;
mod error;
// clippy::all silences style lints on generated code (see the design doc).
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
