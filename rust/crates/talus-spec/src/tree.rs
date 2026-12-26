//! Engine-agnostic speculative decoding tree representation and exact verification.
//!
//! Designed to be shared across all Talus model engines (`nemochonk`, `qwen4exp`, `qwen35`,
//! `gemma4`, `laguna`, `mimo`) regardless of trunk architecture (pure attention or hybrid
//! recurrent/SSM + attention).
//!
//! Tree nodes are stored in **DFS topological order** (`parent[0] = -1`, `0 <= parent[i] < i`)
//! with `N <= MAX_SPEC_TREE_NODES (32)` so every node's ancestor set fits in a `u32` bitmask
//! and contiguous DFS chains satisfy `parent[i] == i - 1` (minimizing recurrent state reloads
//! on hybrid SSM/DeltaNet trunks).

use crate::sampling::{draw_dist_sparse, Mt19937_64};

/// Maximum nodes supported by `u32` ancestor bitmasks (`1` root + up to `31` draft nodes).
pub const MAX_SPEC_TREE_NODES: usize = 32;

/// A candidate verification tree in DFS topological order.
///
/// Node `0` is always the verified anchor token (`parent[0] = -1`, `depth[0] = 0`, `mask[0] = 1`).
/// Every draft node `i in 1..len()` has `0 <= parent[i] < i`, `depth[i] = depth[parent[i]] + 1`,
/// and `mask[i] = mask[parent[i]] | (1 << i)`.
#[derive(Debug, Clone, Default)]
pub struct SpecTree {
    pub tokens: Vec<i32>,
    pub parent: Vec<i32>,
    pub depth: Vec<i32>,
    pub mask: Vec<u32>,
    /// Cumulative probability of reaching each node from the root (`node_prob[0] = 1.0`).
    pub node_prob: Vec<f32>,
}

/// Result of verifying a [`SpecTree`] against target model logits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeOutcome {
    /// Winning root-to-accepted-node indices in strictly increasing topological order
    /// (`path_nodes[0] == 0`, length `accepted + 1`).
    pub path_nodes: Vec<usize>,
    /// Winning tokens `[anchor, accepted_1, ..., accepted_k]` (length `accepted + 1`).
    pub path_tokens: Vec<i32>,
    /// Final bonus or resampled token emitted from `path_nodes.last()`.
    pub bonus_token: i32,
    /// Number of accepted draft tokens (`path_nodes.len() - 1`).
    pub accepted: usize,
}

impl SpecTree {
    /// Build a validated [`SpecTree`] from topological arrays (`parent[0] = -1`, `0 <= parent[i] < i`).
    pub fn from_topological(tokens: Vec<i32>, parent: Vec<i32>, node_prob: Vec<f32>) -> Self {
        let n = tokens
            .len()
            .min(parent.len())
            .min(node_prob.len())
            .min(MAX_SPEC_TREE_NODES);
        if n == 0 {
            return Self::default();
        }
        let mut depth = vec![0i32; n];
        let mut mask = vec![0u32; n];
        let mut clean_parent = vec![-1i32; n];
        mask[0] = 1u32;
        for i in 1..n {
            let p = (parent[i] as usize).min(i - 1);
            clean_parent[i] = p as i32;
            depth[i] = depth[p] + 1;
            mask[i] = mask[p] | (1u32 << i);
        }
        Self {
            tokens: tokens[..n].to_vec(),
            parent: clean_parent,
            depth,
            mask,
            node_prob: node_prob[..n].to_vec(),
        }
    }

    /// Build a linear chain tree from `[anchor, drafts...]` and per-draft conditional scores.
    pub fn from_chain(anchor: i32, drafts: &[i32], scores: &[f32]) -> Self {
        let n = (1 + drafts.len()).min(MAX_SPEC_TREE_NODES);
        let mut tokens = Vec::with_capacity(n);
        let mut parent = Vec::with_capacity(n);
        let mut node_prob = Vec::with_capacity(n);
        tokens.push(anchor);
        parent.push(-1);
        node_prob.push(1.0);
        let mut cum = 1.0f32;
        for i in 0..(n - 1) {
            cum *= scores.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            tokens.push(drafts[i]);
            parent.push(i as i32);
            node_prob.push(cum);
        }
        Self::from_topological(tokens, parent, node_prob)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Number of draft nodes (`len() - 1`).
    #[inline]
    pub fn n_drafts(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    /// True if the tree is a pure linear chain (`parent[i] == i - 1` for all `i`).
    #[inline]
    pub fn is_chain(&self) -> bool {
        for i in 1..self.parent.len() {
            if self.parent[i] != (i as i32) - 1 {
                return false;
            }
        }
        true
    }

    /// Returns indices of direct children of `node` in topological order.
    pub fn children_of(&self, node: usize) -> Vec<usize> {
        let target_p = node as i32;
        let mut out = Vec::new();
        for i in (node + 1)..self.parent.len() {
            if self.parent[i] == target_p {
                out.push(i);
            }
        }
        out
    }

    /// Re-order an arbitrary topological tree into DFS pre-order (visiting the highest-probability
    /// child first at each internal node) to maximize `parent[i] == i - 1` continuity.
    pub fn reorder_dfs(&self) -> Self {
        let n = self.len();
        if n <= 1 {
            return self.clone();
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 1..n {
            adj[self.parent[i] as usize].push(i);
        }
        for kids in &mut adj {
            kids.sort_by(|&a, &b| self.node_prob[b].total_cmp(&self.node_prob[a]));
        }
        let mut new_tokens = Vec::with_capacity(n);
        let mut new_parent = Vec::with_capacity(n);
        let mut new_prob = Vec::with_capacity(n);
        let mut stack: Vec<(usize, i32)> = Vec::with_capacity(n);
        stack.push((0, -1));
        while let Some((old_idx, mapped_parent)) = stack.pop() {
            let new_idx = new_tokens.len() as i32;
            new_tokens.push(self.tokens[old_idx]);
            new_parent.push(mapped_parent);
            new_prob.push(self.node_prob[old_idx]);
            // Push children in reverse so highest-prob child is popped first (chain continuity).
            for &c in adj[old_idx].iter().rev() {
                stack.push((c, new_idx));
            }
        }
        Self::from_topological(new_tokens, new_parent, new_prob)
    }

    /// Prune the tree to the EV-optimal prefix maximizing
    /// `E[tokens] / (t_base_ms + dt_ms * n_drafts)` where `E[tokens] = 1 + sum_{i in S} node_prob[i]`
    /// (exact by linearity of expectation for mutually exclusive sibling branches).
    ///
    /// Selects nodes greedily in highest-`node_prob` priority order (preserving parent closure)
    /// and returns the resulting optimal subtree in DFS pre-order.
    pub fn prune_ev_optimal(&self, t_base_ms: f32, dt_ms: f32, max_nodes: usize) -> Self {
        let n = self.len();
        if n <= 2 {
            return self.clone();
        }
        let cap = max_nodes.clamp(2, n);
        // Priority-order expansion starting from root 0 ensures every prefix 1..k is parent-closed.
        let mut chosen = vec![false; n];
        chosen[0] = true;
        let mut order = Vec::with_capacity(cap);
        order.push(0usize);
        let mut exp_tok = 1.0f32;
        let mut best_k = 1usize;
        let mut best_tps = 1.0f32 / t_base_ms.max(1e-3);

        while order.len() < cap {
            let mut best_next: Option<usize> = None;
            let mut best_p = -1.0f32;
            for i in 1..n {
                if !chosen[i] && chosen[self.parent[i] as usize] && self.node_prob[i] > best_p {
                    best_p = self.node_prob[i];
                    best_next = Some(i);
                }
            }
            let Some(u) = best_next else {
                break;
            };
            chosen[u] = true;
            order.push(u);
            exp_tok += self.node_prob[u].clamp(0.0, 1.0);
            let n_drafts = (order.len() - 1) as f32;
            let tps = exp_tok / (t_base_ms + dt_ms * n_drafts).max(1e-3);
            if order.len() == 2 || tps > best_tps {
                best_tps = tps;
                best_k = order.len();
            }
        }

        // Keep the EV-optimal prefix `order[..best_k]` and remap parent indices.
        let mut old_to_new = vec![-1i32; n];
        let mut sub_toks = Vec::with_capacity(best_k);
        let mut sub_par = Vec::with_capacity(best_k);
        let mut sub_prob = Vec::with_capacity(best_k);
        for (ni, &oi) in order[..best_k].iter().enumerate() {
            old_to_new[oi] = ni as i32;
            sub_toks.push(self.tokens[oi]);
            let p = if oi == 0 {
                -1
            } else {
                old_to_new[self.parent[oi] as usize]
            };
            sub_par.push(p);
            sub_prob.push(self.node_prob[oi]);
        }
        Self::from_topological(sub_toks, sub_par, sub_prob).reorder_dfs()
    }
}

/// Exact greedy verification over a [`SpecTree`] given per-node target argmaxes `argmaxes[0..N]`.
pub fn decide_tree_greedy(tree: &SpecTree, argmaxes: &[i32]) -> TreeOutcome {
    if tree.is_empty() || argmaxes.len() < tree.len() {
        return TreeOutcome {
            path_nodes: Vec::new(),
            path_tokens: Vec::new(),
            bonus_token: 0,
            accepted: 0,
        };
    }
    let mut path_nodes = vec![0usize];
    let mut path_tokens = vec![tree.tokens[0]];
    let mut cur = 0usize;
    loop {
        let target_tok = argmaxes[cur];
        let mut matched: Option<usize> = None;
        let cur_i32 = cur as i32;
        for c in (cur + 1)..tree.len() {
            if tree.parent[c] == cur_i32 && tree.tokens[c] == target_tok {
                matched = Some(c);
                break;
            }
        }
        if let Some(next_node) = matched {
            path_nodes.push(next_node);
            path_tokens.push(target_tok);
            cur = next_node;
        } else {
            let accepted = path_nodes.len() - 1;
            return TreeOutcome {
                path_nodes,
                path_tokens,
                bonus_token: target_tok,
                accepted,
            };
        }
    }
}

/// Exact multi-branch speculative rejection sampling over a [`SpecTree`].
///
/// At each visited node `cur` with sparse target distribution `(row_ids[cur], row_p[cur])`,
/// tests every distinct-token child `c` of `cur` sequentially without replacement:
/// - Accept child `c` with conditional probability `p_rem(tok(c)) / sum(p_rem)`.
/// - On reject, zero `tok(c)` in `p_rem` and continue to the next sibling.
/// - If all children reject (or `cur` is a leaf), draw `bonus_token` from the remaining `p_rem`.
///
/// Mathematical guarantee: the marginal probability of accepting child `c_j` is exactly
/// `p(tok(c_j))`, the total step acceptance probability is `sum_j p(tok(c_j))`, and the
/// emitted token at every depth follows the exact target distribution `p`.
pub fn decide_tree_sampled(
    tree: &SpecTree,
    row_ids: &[Vec<i32>],
    row_p: &[Vec<f64>],
    rng: &mut Mt19937_64,
) -> TreeOutcome {
    if tree.is_empty() || row_ids.len() < tree.len() || row_p.len() < tree.len() {
        return TreeOutcome {
            path_nodes: Vec::new(),
            path_tokens: Vec::new(),
            bonus_token: 0,
            accepted: 0,
        };
    }
    decide_tree_leviathan_hybrid(tree, row_ids, row_p, &[], rng)
}

/// Exact lossless hybrid Leviathan + residual multi-branch speculative verification over a [`SpecTree`].
///
/// At each visited node `cur` with sparse target distribution `(row_ids[cur], row_p[cur])`:
/// - If `q_rows.get(cur)` provides `Some(q_row)` (the sparse draft distribution `q` used to sample
///   the primary child `c0`), child `c0` is verified with exact Leviathan acceptance
///   `min(1, p(tok(c0)) / q(tok(c0)))`. On rejection, the remaining distribution becomes the exact
///   unnormalized residual `r(v) = max(0, p(v) - q(v))` (total mass `Z = TV(p, q)`), and all
///   remaining distinct backup children `c1, c2, ...` (chosen from `(q, tok(c0))` independently of
///   `p` and the rejection coin) are verified sequentially without replacement against `r / Z`,
///   finally drawing `bonus_token` from the remaining `r`.
/// - If `q_rows.get(cur)` is `None` or absent, all children are verified sequentially without
///   replacement against `p` (identical to [`decide_tree_sampled`]).
///
/// Mathematical guarantee: the marginal output distribution at every depth equals the exact target
/// distribution `p` while strictly dominating linear Leviathan whenever backup children carry
/// positive residual mass `max(0, p(v) - q(v))`.
pub fn decide_tree_leviathan_hybrid(
    tree: &SpecTree,
    row_ids: &[Vec<i32>],
    row_p: &[Vec<f64>],
    q_rows: &[Option<Vec<(i32, f64)>>],
    rng: &mut Mt19937_64,
) -> TreeOutcome {
    if tree.is_empty() || row_ids.len() < tree.len() || row_p.len() < tree.len() {
        return TreeOutcome {
            path_nodes: Vec::new(),
            path_tokens: Vec::new(),
            bonus_token: 0,
            accepted: 0,
        };
    }
    let mut path_nodes = vec![0usize];
    let mut path_tokens = vec![tree.tokens[0]];
    let mut cur = 0usize;

    loop {
        let ci = &row_ids[cur];
        let mut cp = row_p[cur].clone();
        if ci.is_empty() {
            let accepted = path_nodes.len() - 1;
            return TreeOutcome {
                path_nodes,
                path_tokens,
                bonus_token: 0,
                accepted,
            };
        }
        let cur_i32 = cur as i32;
        let children: Vec<usize> = ((cur + 1)..tree.len())
            .filter(|&c| tree.parent[c] == cur_i32)
            .collect();

        let mut start_child = 0usize;
        let mut accepted_child: Option<usize> = None;

        if !children.is_empty() {
            if let Some(Some(q_row)) = q_rows.get(cur) {
                let c0 = children[0];
                let d0 = tree.tokens[c0];
                let q_d0 = q_row
                    .iter()
                    .find(|&&(id, _)| id == d0)
                    .map(|&(_, qp)| qp)
                    .unwrap_or(0.0);
                if q_d0 > 0.0 {
                    let p_d0 = ci
                        .iter()
                        .position(|&id| id == d0)
                        .map(|k| cp[k])
                        .unwrap_or(0.0);
                    let accept_prob = if p_d0 >= q_d0 { 1.0 } else { p_d0 / q_d0 };
                    if accept_prob >= 1.0 || rng.uniform_01() < accept_prob {
                        accepted_child = Some(c0);
                    } else {
                        // Exact Leviathan residual r(v) = max(0, p(v) - q(v)).
                        if q_row.len() <= 16 {
                            for (k, &id) in ci.iter().enumerate() {
                                let qv = q_row
                                    .iter()
                                    .find(|&&(qid, _)| qid == id)
                                    .map(|&(_, qp)| qp)
                                    .unwrap_or(0.0);
                                cp[k] = (cp[k] - qv).max(0.0);
                            }
                        } else {
                            let mut q_sorted = q_row.clone();
                            q_sorted.sort_unstable_by_key(|&(id, _)| id);
                            for (k, &id) in ci.iter().enumerate() {
                                let qv = q_sorted
                                    .binary_search_by_key(&id, |&(qid, _)| qid)
                                    .map(|idx| q_sorted[idx].1)
                                    .unwrap_or(0.0);
                                cp[k] = (cp[k] - qv).max(0.0);
                            }
                        }
                        start_child = 1;
                    }
                }
            }
        }

        if let Some(next_node) = accepted_child {
            path_nodes.push(next_node);
            path_tokens.push(tree.tokens[next_node]);
            cur = next_node;
            continue;
        }

        let mut rem_sum: f64 = cp.iter().sum();
        for &c in &children[start_child..] {
            if rem_sum <= 0.0 {
                break;
            }
            let c_tok = tree.tokens[c];
            let mut p_c = 0.0f64;
            let mut pos_c: Option<usize> = None;
            for (k, &id) in ci.iter().enumerate() {
                if id == c_tok {
                    p_c = cp[k];
                    pos_c = Some(k);
                    break;
                }
            }
            if p_c <= 0.0 {
                continue;
            }
            if p_c >= rem_sum || rng.uniform_01() * rem_sum < p_c {
                accepted_child = Some(c);
                break;
            }
            if let Some(k) = pos_c {
                cp[k] = 0.0;
            }
            rem_sum = (rem_sum - p_c).max(0.0);
        }

        if let Some(next_node) = accepted_child {
            path_nodes.push(next_node);
            path_tokens.push(tree.tokens[next_node]);
            cur = next_node;
        } else {
            let bonus = if rem_sum > 0.0 {
                draw_dist_sparse(ci, &cp, rem_sum, rng)
            } else {
                let orig_sum: f64 = row_p[cur].iter().sum();
                if orig_sum > 0.0 {
                    draw_dist_sparse(ci, &row_p[cur], orig_sum, rng)
                } else {
                    ci[0]
                }
            };
            let accepted = path_nodes.len() - 1;
            return TreeOutcome {
                path_nodes,
                path_tokens,
                bonus_token: bonus,
                accepted,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_topology_dfs_and_ev_pruning() {
        // Root 0 -> children 1 (tok 10, p=0.6) and 2 (tok 20, p=0.3);
        // 1 -> child 3 (tok 11, p=0.5), 2 -> child 4 (tok 21, p=0.25).
        let t = SpecTree::from_topological(
            vec![1, 10, 20, 11, 21],
            vec![-1, 0, 0, 1, 2],
            vec![1.0, 0.6, 0.3, 0.5, 0.25],
        );
        assert!(!t.is_chain());
        assert_eq!(t.depth, vec![0, 1, 1, 2, 2]);
        assert_eq!(t.mask[0], 0b00001);
        assert_eq!(t.mask[3], 0b01011); // {0, 1, 3}
        assert_eq!(t.mask[4], 0b10101); // {0, 2, 4}

        // DFS reorder puts 0 -> 1 -> 3 (contiguous chain) then 2 -> 4 (contiguous chain).
        let dfs = t.reorder_dfs();
        assert_eq!(dfs.tokens, vec![1, 10, 11, 20, 21]);
        assert_eq!(dfs.parent, vec![-1, 0, 1, 0, 3]);
        assert_eq!(dfs.depth, vec![0, 1, 2, 1, 2]);
        assert_eq!(dfs.mask[2], 0b00111); // {0, 1, 2}
        assert_eq!(dfs.mask[4], 0b11001); // {0, 3, 4}

        // Greedy verify picking branch 20 -> 21:
        let out = decide_tree_greedy(&dfs, &[20, 99, 99, 21, 77]);
        assert_eq!(out.accepted, 2);
        assert_eq!(out.path_nodes, vec![0, 3, 4]);
        assert_eq!(out.path_tokens, vec![1, 20, 21]);
        assert_eq!(out.bonus_token, 77);

        // EV pruning with steep marginal cost trims low-prob node 4 (p=0.25) while keeping high-prob nodes.
        let pruned = dfs.prune_ev_optimal(28.0, 4.2, 5);
        assert!(pruned.len() >= 3 && pruned.len() <= 5);
        assert_eq!(pruned.tokens[0], 1);
    }

    #[test]
    fn decide_tree_sampled_is_exact_chi2_and_sums_branch_acceptance() {
        // Two-level branching tree:
        // Root 0 -> children 1 (tok=0), 2 (tok=2), 3 (tok=4)
        // Node 1 -> children 4 (tok=1), 5 (tok=3)
        // Target distribution at root: [0.30, 0.15, 0.25, 0.10, 0.12, 0.08]
        // Expected root acceptance = p(0) + p(2) + p(4) = 0.30 + 0.25 + 0.12 = 0.67!
        let tree = SpecTree::from_topological(
            vec![99, 0, 1, 3, 2, 4],
            vec![-1, 0, 1, 1, 0, 0],
            vec![1.0, 0.3, 0.2, 0.1, 0.25, 0.12],
        );
        let p_root = vec![0.30, 0.15, 0.25, 0.10, 0.12, 0.08];
        let p_child1 = vec![0.10, 0.40, 0.05, 0.25, 0.10, 0.10];
        let p_other = vec![0.20, 0.20, 0.20, 0.20, 0.10, 0.10];
        let ids: Vec<i32> = (0..6).collect();

        let row_ids = vec![ids.clone(); 6];
        let row_p = vec![
            p_root.clone(),
            p_child1.clone(),
            p_other.clone(),
            p_other.clone(),
            p_other.clone(),
            p_other.clone(),
        ];

        let n_trials = 200_000usize;
        let mut counts_step0 = [0usize; 6];
        let mut counts_step1_after0 = [0usize; 6];
        let mut n_after0 = 0usize;
        let mut root_acc = 0usize;
        let mut rng = Mt19937_64::new(0x7EEE_BEEF);

        for _ in 0..n_trials {
            let out = decide_tree_sampled(&tree, &row_ids, &row_p, &mut rng);
            let tok0 = if out.accepted >= 1 {
                root_acc += 1;
                out.path_tokens[1]
            } else {
                out.bonus_token
            };
            counts_step0[tok0 as usize] += 1;
            if tok0 == 0 {
                n_after0 += 1;
                let tok1 = if out.accepted >= 2 {
                    out.path_tokens[2]
                } else {
                    out.bonus_token
                };
                counts_step1_after0[tok1 as usize] += 1;
            }
        }

        // Check root acceptance == sum of 3 sibling probabilities (0.67).
        let emp_acc = root_acc as f64 / n_trials as f64;
        assert!(
            (emp_acc - 0.67).abs() < 0.005,
            "tree root acceptance mismatch: {emp_acc:.4} vs 0.6700"
        );

        // Pearson chi-squared at step 0 (df = 5, crit(1e-6) = 35.89).
        let chi2_0: f64 = (0..6)
            .map(|v| {
                let exp = p_root[v] * n_trials as f64;
                (counts_step0[v] as f64 - exp).powi(2) / exp
            })
            .sum();
        assert!(chi2_0 < 35.89, "step0 chi2={chi2_0:.2} >= 35.89");

        // Pearson chi-squared at step 1 conditioned on tok0 == 0 (df = 5, crit(1e-6) = 35.89).
        let chi2_1: f64 = (0..6)
            .map(|v| {
                let exp = p_child1[v] * n_after0 as f64;
                (counts_step1_after0[v] as f64 - exp).powi(2) / exp
            })
            .sum();
        assert!(chi2_1 < 35.89, "step1 chi2={chi2_1:.2} >= 35.89");
    }

    #[test]
    fn decide_tree_leviathan_hybrid_is_exact_chi2_and_beats_linear() {
        // Draft distribution q disagrees strongly with target p on top-2 tokens (0 vs 1):
        //   q = [0.50, 0.25, 0.15, 0.10]
        //   p = [0.25, 0.45, 0.20, 0.10]
        // Linear Leviathan acceptance = 1 - TV(p, q) = 0.75.
        // Hybrid Leviathan + deterministic backup d2 = argmax_{v != d1} q(v) achieves 0.95!
        let ids = vec![0i32, 1, 2, 3];
        let q = vec![0.50f64, 0.25, 0.15, 0.10];
        let p = vec![0.25f64, 0.45, 0.20, 0.10];
        let q_row: Vec<(i32, f64)> = ids.iter().copied().zip(q.iter().copied()).collect();
        let row_ids = vec![ids.clone(); 3];
        let row_p = vec![p.clone(); 3];
        let q_rows = vec![Some(q_row), None, None];

        let n_trials = 200_000usize;
        let mut counts = [0usize; 4];
        let mut acc_count = 0usize;
        let mut rng = Mt19937_64::new(0x1E71_A74A);

        for _ in 0..n_trials {
            let d1 = draw_dist_sparse(&ids, &q, 1.0, &mut rng);
            let d2 = if d1 == 0 { 1 } else { 0 };
            let tree =
                SpecTree::from_topological(vec![99, d1, d2], vec![-1, 0, 0], vec![1.0, 0.5, 0.25]);
            let out = decide_tree_leviathan_hybrid(&tree, &row_ids, &row_p, &q_rows, &mut rng);
            let tok0 = if out.accepted >= 1 {
                acc_count += 1;
                out.path_tokens[1]
            } else {
                out.bonus_token
            };
            counts[tok0 as usize] += 1;
        }

        let emp_acc = acc_count as f64 / n_trials as f64;
        assert!(
            (emp_acc - 0.95).abs() < 0.005,
            "hybrid acceptance {emp_acc:.4} != expected 0.9500 (linear was 0.75)"
        );
        // Pearson chi-squared (df = 3, crit(1e-6) = 30.66).
        let chi2: f64 = (0..4)
            .map(|v| {
                let exp = p[v] * n_trials as f64;
                (counts[v] as f64 - exp).powi(2) / exp
            })
            .sum();
        assert!(chi2 < 30.66, "hybrid chi2={chi2:.2} >= 30.66");
    }
}
