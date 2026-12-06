//! 并入的 UTN #57 字形引擎（mongol-norm）上游回归测试集。

#[path = "norm/common/mod.rs"]
mod common;

#[path = "norm/canonical_golden.rs"]
mod canonical_golden;
#[path = "norm/control_policy.rs"]
mod control_policy;
#[path = "norm/core_hud.rs"]
mod core_hud;
#[path = "norm/eac_hud.rs"]
mod eac_hud;
#[path = "norm/fuzz.rs"]
mod fuzz;
#[path = "norm/joiners.rs"]
mod joiners;
#[path = "norm/json.rs"]
mod json;
#[path = "norm/normalize.rs"]
mod normalize;
#[path = "norm/phase_trace_golden.rs"]
mod phase_trace_golden;
#[path = "norm/positioned.rs"]
mod positioned;
#[path = "norm/redundant_zwj.rs"]
mod redundant_zwj;
#[path = "norm/round_trip.rs"]
mod round_trip;
#[path = "norm/shape_detailed.rs"]
mod shape_detailed;
#[path = "norm/shaper.rs"]
mod shaper;
#[path = "norm/written_units.rs"]
mod written_units;
#[path = "norm/written_units_doc.rs"]
mod written_units_doc;
#[path = "norm/zwnj.rs"]
mod zwnj;
