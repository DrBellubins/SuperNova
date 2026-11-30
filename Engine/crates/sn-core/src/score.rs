//! Scoring a token sequence under one model, and comparing two models' scores (`sn score`, AWQ phase E).
//!
//! Two checkpoints of the same model in two encodings (the Q4_K_M GGUF and the `q4_ag128` image) are
//! not bit-identical and never will be (`Docs/awq-plan.md` §8), so "is the new encoding still the
//! same model" is a question about *distributions over real text*, not about logits matching. This
//! module is the arithmetic that answers it; `sn-hip` produces the rows (one logits row per prompt
//! position) and `sn score` writes/reads them as JSON so the two models never have to be resident at
//! once — the two weight slabs do not fit on this card, and comparing them in one process would be a
//! lie about memory anyway.
//!
//! What each number is, exactly:
//!
//! * **`mean_ce` / `ppl`** — the mean cross-entropy, in nats, of *the tokens the text actually
//!   contains*, under this model. Exact. This is the only quality number here that is not relative:
//!   both models are asked the same questions on the same text, and the difference of their means is
//!   the cost of the re-encoding. It is a perplexity over the prompt corpus, not over held-out text,
//!   and says nothing about task quality beyond that.
//! * **`agree`** — the fraction of positions whose argmax is the same id in both models. Exact.
//! * **`topk_overlap`** — the fraction of one model's top-k ids that the other also ranks in its
//!   top-k. Exact for that k, and it is the number that separates "the head moved a little" from
//!   "the head disagrees".
//! * **`max_dlp`** — the largest |Δ log p| found among the candidates that are in **both** top-k
//!   sets. A *bound*, not a distance: it says nothing about the mass outside the two top-k sets, and
//!   a low value with a low `topk_overlap` is a disagreement, not an agreement.
//! * **`rank_of_ref_top1`** — when the argmaxes differ, where the reference's top-1 sits in the other
//!   model's top-k, or `None` when it is outside the top-k entirely.
//!
//! Rows are keyed by `(prompt id, position)`, so a comparison refuses rather than guessing when the
//! two runs scored different text: an id that is in one file and not the other is an error, because a
//! silently shorter intersection would quietly drop the hardest prompts.

use crate::error::{Error, Result};
use crate::json::Json;

/// One scored position: the log-probability of the token that actually followed, and this model's own
/// top-k at that position (`top[0]` is the argmax). `top` is in descending order.
#[derive(Debug, Clone)]
pub struct Row {
    pub pos: usize,
    /// The token that actually followed in the text (what `lp` is the log-probability *of*).
    pub tok: u32,
    pub lp: f64,
    pub top: Vec<(u32, f32)>,
}

/// One prompt's worth of rows. `id` is the caller's name for the prompt (its ids-file stem), which is
/// how two runs of the same prompt find each other.
#[derive(Debug, Clone)]
pub struct PromptScore {
    pub id: String,
    pub rows: Vec<Row>,
}

impl PromptScore {
    pub fn mean_ce(&self) -> f64 {
        if self.rows.is_empty() {
            return 0.0;
        }
        self.rows.iter().map(|r| -r.lp).sum::<f64>() / self.rows.len() as f64
    }
}

/// Everything `sn score` measured in one run against one model.
#[derive(Debug, Clone)]
pub struct Scored {
    pub model: String,
    pub prompts: Vec<PromptScore>,
}

impl Scored {
    pub fn mean_ce(&self) -> f64 {
        let n: usize = self.prompts.iter().map(|p| p.rows.len()).sum();
        if n == 0 {
            return 0.0;
        }
        self.prompts.iter().map(|p| p.mean_ce() * p.rows.len() as f64).sum::<f64>() / n as f64
    }
    pub fn ppl(&self) -> f64 {
        self.mean_ce().exp()
    }
    pub fn positions(&self) -> usize {
        self.prompts.iter().map(|p| p.rows.len()).sum()
    }
}

/// Score one logits row: the log-probability of `next` plus the top-k ids.
///
/// The log-sum-exp is accumulated in f64 with a max shift. The row is 248 320 wide and its values
/// span ~30 nats, so an f32 sum would move `lp` by ~1e-5 — larger than the differences this module
/// exists to measure between two quantisations of the same weights.
pub fn score_row(logits: &[f32], next: u32, k: usize) -> Row {
    let (mut mx, mut sum) = (f32::NEG_INFINITY, 0.0f64);
    for &v in logits {
        if v > mx {
            mx = v;
        }
    }
    for &v in logits {
        sum += (v as f64 - mx as f64).exp();
    }
    let lse = mx as f64 + sum.ln();
    let lp = if (next as usize) < logits.len() {
        logits[next as usize] as f64 - lse
    } else {
        f64::NEG_INFINITY
    };
    Row { pos: 0, tok: next, lp, top: top_k(logits, k) }
}

/// The k largest values, descending. `select_nth_unstable_by` over a 248 320-wide row is linear-ish
/// and allocation-free apart from the k-vector; sorting the row would cost an O(n log n) that the
/// measurement does not need.
pub fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let k = k.min(logits.len());
    if k == 0 {
        return Vec::new();
    }
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.select_nth_unstable_by(k - 1, |a, b| {
        logits[*b as usize].total_cmp(&logits[*a as usize])
    });
    idx.truncate(k);
    idx.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
    idx.into_iter().map(|i| (i, logits[i as usize])).collect()
}

/// One prompt compared between two runs, position by position.
#[derive(Debug, Clone, Default)]
pub struct PromptDiff {
    pub id: String,
    pub positions: usize,
    pub agree: usize,
    /// Σ (ce_b − ce_a) over the positions both scored: positive means B is worse on this text.
    pub ce_sum: f64,
    /// |top_a ∩ top_b| summed over positions, and Σ|top_a| — the ratio is the overlap rate.
    pub topk_overlap: usize,
    pub topk_seen: usize,
    pub max_dlp: f64,
    /// Positions where the argmaxes differed and where the reference's top-1 landed in the other's
    /// top-k (index into that list); `None` when it was outside the top-k.
    pub off_rank: Vec<Option<usize>>,
}

/// The whole comparison: `a` is the reference (the model being compared *against*).
#[derive(Debug, Clone)]
pub struct Diff {
    pub a: String,
    pub b: String,
    pub positions: usize,
    pub agree: usize,
    pub mean_ce_a: f64,
    pub mean_ce_b: f64,
    pub prompts: Vec<PromptDiff>,
}

impl Diff {
    pub fn agreement(&self) -> f64 {
        if self.positions == 0 {
            return 0.0;
        }
        self.agree as f64 / self.positions as f64
    }
    /// Mean ΔCE (nats/token) of B over A: positive means B assigns less probability to real text.
    pub fn delta_ce(&self) -> f64 {
        if self.positions == 0 {
            return 0.0;
        }
        self.prompts.iter().map(|p| p.ce_sum).sum::<f64>() / self.positions as f64
    }
    /// |top_a ∩ top_b| / |top_a|, over every scored position: of the candidates the reference
    /// considers plausible, what fraction the other model still ranks in its own top-k.
    pub fn topk_overlap(&self) -> f64 {
        let seen: usize = self.prompts.iter().map(|p| p.topk_seen).sum();
        if seen == 0 {
            return 0.0;
        }
        self.prompts.iter().map(|p| p.topk_overlap).sum::<usize>() as f64 / seen as f64
    }
    pub fn worst_dlp(&self) -> f64 {
        self.prompts.iter().map(|p| p.max_dlp).fold(0.0f64, f64::max)
    }
    /// Positions where the two argmaxes differed, and how many of them still put the reference's
    /// top-1 somewhere in the other's top-k.
    pub fn disagreements(&self) -> (usize, usize) {
        let all: Vec<&Option<usize>> = self.prompts.iter().flat_map(|p| p.off_rank.iter()).collect();
        (all.len(), all.iter().filter(|r| r.is_some()).count())
    }
}

/// Compare two runs position by position. The k for the overlap/distance numbers is the `top` length
/// the rows actually carry, so both sides must have been scored with the same `--top`.
pub fn compare(a: &Scored, b: &Scored) -> Result<Diff> {
    let mut out = Diff {
        a: a.model.clone(),
        b: b.model.clone(),
        positions: 0,
        agree: 0,
        mean_ce_a: a.mean_ce(),
        mean_ce_b: b.mean_ce(),
        prompts: Vec::new(),
    };
    for pa in &a.prompts {
        let pb = b
            .prompts
            .iter()
            .find(|p| p.id == pa.id)
            .ok_or_else(|| Error::msg(format!("the comparison run has no prompt {:?}", pa.id)))?;
        let mut d = PromptDiff { id: pa.id.clone(), ..Default::default() };
        for ra in &pa.rows {
            let rb = match pb.rows.iter().find(|r| r.pos == ra.pos) {
                Some(r) => r,
                None => continue,
            };
            d.positions += 1;
            out.positions += 1;
            d.ce_sum += -rb.lp - -ra.lp;
            let (ta, tb) = (ra.top.first().map(|t| t.0), rb.top.first().map(|t| t.0));
            if ta.is_some() && ta == tb {
                d.agree += 1;
                out.agree += 1;
            } else {
                // Where does the reference's answer rank in the other model's list?
                d.off_rank.push(ta.and_then(|x| rb.top.iter().position(|t| t.0 == x)));
            }
            // Δ log p over the candidates both kept, and the size of the two sets' intersection.
            let mut worst = 0.0f64;
            d.topk_seen += ra.top.len();
            for (id, lpa) in &ra.top {
                if let Some(other) = rb.top.iter().find(|t| t.0 == *id) {
                    d.topk_overlap += 1;
                    let dd = (other.1 as f64 - *lpa as f64).abs();
                    if dd > worst {
                        worst = dd;
                    }
                }
            }
            if worst > d.max_dlp {
                d.max_dlp = worst;
            }
        }
        out.prompts.push(d);
    }
    if let Some(extra) = b.prompts.iter().find(|p| !a.prompts.iter().any(|q| q.id == p.id)) {
        return Err(Error::msg(format!(
            "the reference run has no prompt {:?} — score the same prompts on both sides",
            extra.id
        )));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// the on-disk form (`--out` / `--against`)
// ---------------------------------------------------------------------------------------------

pub fn to_json(s: &Scored) -> Json {
    Json::object([
        ("object", Json::Str("sn.score".into())),
        ("model", Json::Str(s.model.clone())),
        ("positions", Json::Num(s.positions() as f64)),
        ("mean_ce", Json::Num(s.mean_ce())),
        ("ppl", Json::Num(s.ppl())),
        (
            "prompts",
            Json::Arr(
                s.prompts
                    .iter()
                    .map(|p| {
                        Json::object([
                            ("id", Json::Str(p.id.clone())),
                            ("mean_ce", Json::Num(p.mean_ce())),
                            (
                                "rows",
                                Json::Arr(
                                    p.rows
                                        .iter()
                                        .map(|r| {
                                            Json::object([
                                                ("pos", Json::Num(r.pos as f64)),
                                                ("tok", Json::Num(r.tok as f64)),
                                                ("lp", Json::Num(r.lp)),
                                                (
                                                    "top",
                                                    Json::Arr(
                                                        r.top
                                                            .iter()
                                                            .map(|(id, v)| {
                                                                Json::Arr(vec![
                                                                    Json::Num(*id as f64),
                                                                    Json::Num(*v as f64),
                                                                ])
                                                            })
                                                            .collect(),
                                                    ),
                                                ),
                                            ])
                                        })
                                        .collect(),
                                ),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

pub fn from_json(j: &Json) -> Result<Scored> {
    if j.get("object").and_then(|v| v.as_str()) != Some("sn.score") {
        return Err(Error::msg("not an sn.score file (no {\"object\":\"sn.score\"} header)"));
    }
    let model = j.get("model").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let mut prompts = Vec::new();
    for p in j.get("prompts").and_then(|v| v.as_arr()).unwrap_or(&[]).iter() {
        let id = p.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let mut rows = Vec::new();
        for r in p.get("rows").and_then(|v| v.as_arr()).unwrap_or(&[]).iter() {
            rows.push(Row {
                pos: r.get("pos").and_then(|v| v.as_usize()).unwrap_or(0),
                tok: r.get("tok").and_then(|v| v.as_u32()).unwrap_or(0),
                lp: r.get("lp").and_then(|v| v.as_f64()).unwrap_or(f64::NEG_INFINITY),
                top: r
                    .get("top")
                    .and_then(|v| v.as_arr())
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|t| {
                        let a = t.as_arr()?;
                        Some((a.first()?.as_u32()?, a.get(1)?.as_f64()? as f32))
                    })
                    .collect(),
            });
        }
        prompts.push(PromptScore { id, rows });
    }
    Ok(Scored { model, prompts })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(ids: &[(u32, f32)], next: u32) -> Vec<f32> {
        let mut v = vec![-100.0f32; 64];
        for (i, x) in ids {
            v[*i as usize] = *x;
        }
        let _ = next;
        v
    }

    #[test]
    fn log_probabilities_of_a_row_sum_to_one() {
        let logits = row(&[(1, 2.0), (2, 0.0), (3, -1.0)], 1);
        let r = score_row(&logits, 2, 4);
        // The definition of `lp`: exponentiating every value of the row back and summing returns 1.
        // `lp` is one token's log-probability, so the invariant lives at the log-sum-exp:
        // `lse = logits[next] - lp`, and exponentiating the row against *that* sums to 1.
        let lse = logits[2] as f64 - r.lp;
        let total: f64 = logits.iter().map(|v| (*v as f64 - lse).exp()).sum();
        assert!((total - 1.0).abs() < 1e-6, "got {total}");
        // `top` is a subset of the row, descending, starting at the maximum.
        assert_eq!(r.top[0].0, 1);
        assert!(r.top.windows(2).all(|w| w[0].1 >= w[1].1));
        assert_eq!(r.lp, -(2.0f64.exp() + 1.0 + (-1.0f64).exp() + 61.0 * (-100.0f64).exp()).ln());
    }

    #[test]
    fn the_scored_token_is_the_one_the_text_contains() {
        let logits = row(&[(5, 1.0), (9, 3.0)], 9);
        let a = score_row(&logits, 5, 2);
        let b = score_row(&logits, 9, 2);
        assert!(a.lp < b.lp);
        assert_eq!(a.tok, 5);
        assert_eq!(b.top[0].0, 9);
    }

    #[test]
    fn top_k_is_sorted_and_complete() {
        let mut logits = vec![0.0f32; 10];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = i as f32;
        }
        let t = top_k(&logits, 4);
        assert_eq!(t.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![9, 8, 7, 6]);
        assert!(top_k(&logits, 0).is_empty());
        assert_eq!(top_k(&logits, 99).len(), 10);
    }

    /// One row of a synthetic fixture: position, scored token, top-k as (id, log p) pairs.
    type RowSpec<'a> = (usize, u32, &'a [(&'a u32, &'a f32)]);

    fn scored(model: &str, id: &str, rows: &[RowSpec<'_>]) -> Scored {
        let rs = rows
            .iter()
            .map(|(pos, tok, top)| Row {
                pos: *pos,
                tok: *tok,
                lp: -0.5,
                top: top.iter().map(|(i, v)| (**i, **v)).collect(),
            })
            .collect();
        Scored { model: model.into(), prompts: vec![PromptScore { id: id.into(), rows: rs }] }
    }

    #[test]
    fn a_identical_model_scores_zero_difference() {
        let x = scored("m", "p", &[(0, 7, &[(&7u32, &-0.1f32), (&8, &-2.0)]), (1, 8, &[(&8, &-0.2)])]);
        let y = scored("m", "p", &[(0, 7, &[(&7, &-0.1), (&8, &-2.0)]), (1, 8, &[(&8, &-0.2)])]);
        let d = compare(&x, &y).unwrap();
        assert_eq!(d.positions, 2);
        assert_eq!(d.agree, 2);
        assert_eq!(d.disagreements(), (0, 0));
        assert!(d.delta_ce().abs() < 1e-12);
        assert!((d.topk_overlap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_disagreement_names_where_the_reference_answer_landed() {
        let a = scored("ref", "p", &[(0, 7, &[(&7u32, &-0.1f32), (&8, &-0.5)])]);
        let b = scored("new", "p", &[(0, 7, &[(&8u32, &-0.2f32), (&7, &-0.9)])]);
        let d = compare(&a, &b).unwrap();
        assert_eq!(d.agree, 0);
        assert_eq!(d.disagreements(), (1, 1));
        assert_eq!(d.prompts[0].off_rank[0], Some(1));
        // both top-2 sets are the same two ids, so the overlap is complete and the distance is the
        // largest gap between them (the -0.9/-0.5 pair, 0.4 nats)
        assert!((d.topk_overlap() - 1.0).abs() < 1e-9);
        assert!((d.worst_dlp() - 0.8).abs() < 1e-5); // id 7: -0.1 in the reference, -0.9 in the other
    }

    #[test]
    fn an_unranked_reference_answer_is_reported_as_outside() {
        let a = scored("ref", "p", &[(0, 7, &[(&7u32, &-0.1f32)])]);
        let b = scored("new", "p", &[(0, 7, &[(&8u32, &-0.2f32), (&9, &-0.3)])]);
        let d = compare(&a, &b).unwrap();
        assert_eq!(d.disagreements(), (1, 0));
        assert_eq!(d.prompts[0].off_rank[0], None);
        assert_eq!(d.topk_overlap(), 0.0);
    }

    #[test]
    fn comparing_different_prompts_is_an_error_not_a_shorter_intersection() {
        let a = scored("ref", "hard-prompt", &[(0, 7, &[(&7u32, &-0.1f32)])]);
        let b = scored("new", "easy-prompt", &[(0, 7, &[(&7, &-0.1)])]);
        assert!(compare(&a, &b).is_err());
        // One side holding a prompt the other does not is an error in both directions: silently
        // intersecting would drop a prompt and report a calmer comparison than was measured.
        let mut b2 = scored("new", "hard-prompt", &[(0, 7, &[(&7, &-0.1)])]);
        b2.prompts.push(scored("new", "extra", &[(0, 7, &[(&7, &-0.1)])]).prompts.remove(0));
        assert!(compare(&a, &b2).is_err());
        assert!(compare(&b2, &a).is_err());
    }

    #[test]
    fn the_json_form_round_trips() {
        let s = scored("m", "p", &[(0, 7, &[(&7u32, &-0.125f32)]), (3, 8, &[(&8, &-0.5)])]);
        let back = from_json(&to_json(&s)).unwrap();
        assert_eq!(back.prompts[0].rows.len(), 2);
        assert_eq!(back.prompts[0].rows[1].pos, 3);
        assert_eq!(back.prompts[0].rows[0].top[0], (7, -0.125));
        assert!((back.mean_ce() - s.mean_ce()).abs() < 1e-12);
        assert!(from_json(&Json::object([("object", Json::Str("other".into()))])).is_err());
    }
}
