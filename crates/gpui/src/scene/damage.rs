//! Diffs two consecutive `Scene`s to find a conservative region of the
//! framebuffer that changed, so a backend can redraw and present only that
//! region.
//!
//! # Approach
//!
//! A pixel's final color is fully determined by the subsequence of primitives
//! covering it, applied in draw order. So the diff aligns the two frames'
//! primitive sequences by *content* (a primitive's `order` field is a
//! per-frame counter, not an identity, and is deliberately excluded from
//! matching): any pixel covered only by matched, relative-order-preserving
//! pairs provably didn't change, so damage is the union of the bounds of
//! everything that failed to match. Relative order across primitive types is
//! validated separately in [`damage_reordered_pairs`], since matching runs
//! per type array.
//!
//! Damage may over-report (costing redundant GPU work) but must never
//! under-report (which would leave stale pixels on screen).

use crate::{
    Bounds, MonochromeSprite, PaintSurface, PaintedPath, Point, PolychromeSprite, Quad,
    ScaledPixels, Scene, Shadow, SubpixelSprite, Underline,
};
use smallvec::SmallVec;

/// The maximum number of rectangles tracked in [`SceneDamage::Rects`]. Adding
/// more coalesces the closest pair, trading precision for bounded cost.
pub const MAX_DAMAGE_RECTS: usize = 8;

/// The region of the framebuffer that changed between two frames.
#[derive(Clone, Debug)]
pub enum SceneDamage {
    /// Everything must be redrawn (e.g. the previous contents are invalid).
    Full,
    /// Only these rectangles changed, in scaled/device pixels.
    Rects(DamageRects),
    /// Nothing changed; the frame's presentation can be skipped.
    Unchanged,
}

/// A bounded set of damaged rectangles that together cover every changed
/// pixel. Rectangles are pairwise disjoint, so a renderer may draw each
/// region's pixels exactly once (overlap would double-blend translucent
/// content).
#[derive(Clone, Debug, Default)]
pub struct DamageRects(SmallVec<[Bounds<ScaledPixels>; MAX_DAMAGE_RECTS]>);

impl DamageRects {
    /// The damaged rectangles.
    pub fn as_slice(&self) -> &[Bounds<ScaledPixels>] {
        &self.0
    }

    /// Whether any damaged rectangle contains `point`.
    pub fn contains_point(&self, point: &Point<ScaledPixels>) -> bool {
        self.0.iter().any(|rect| rect.contains(point))
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Adds a damaged rectangle, keeping the set pairwise disjoint by
    /// absorbing every intersecting rectangle into the new one, and
    /// coalescing with the closest rectangle when the cap is exceeded.
    /// Empty and non-finite rectangles are ignored.
    fn add(&mut self, rect: Bounds<ScaledPixels>) {
        if !(rect.size.width.0 > 0.0 && rect.size.height.0 > 0.0)
            || !rect.origin.x.0.is_finite()
            || !rect.origin.y.0.is_finite()
            || !rect.size.width.0.is_finite()
            || !rect.size.height.0.is_finite()
        {
            return;
        }
        // Round before coalescing: disjoint logical bounds can cover the same device pixel.
        let mut rect = Bounds::from_corners(
            rect.origin.map(|p| ScaledPixels(p.0.floor())),
            rect.bottom_right().map(|p| ScaledPixels(p.0.ceil())),
        );
        loop {
            // Absorb everything the (growing) rectangle intersects. Each
            // union can newly intersect further rectangles, so scan to a
            // fixpoint; the set shrinks every iteration.
            while let Some(index) = self
                .0
                .iter()
                .position(|existing| existing.intersects(&rect))
            {
                rect = self.0.swap_remove(index).union(&rect);
            }
            if self.0.len() < MAX_DAMAGE_RECTS {
                self.0.push(rect);
                return;
            }
            // At the cap: coalesce with the disjoint rectangle whose union
            // wastes the least area, then re-check for new intersections.
            let mut best = (0, f32::INFINITY);
            for (index, existing) in self.0.iter().enumerate() {
                let waste = area(&existing.union(&rect)) - area(existing) - area(&rect);
                if waste < best.1 {
                    best = (index, waste);
                }
            }
            rect = self.0.swap_remove(best.0).union(&rect);
        }
    }
}

fn area(rect: &Bounds<ScaledPixels>) -> f32 {
    rect.size.width.0 * rect.size.height.0
}

/// By default, the scene diff matches primitives by content, ignoring their
/// per-frame `order` values. Set `GPUI_EXPERIMENTAL_ORDER_TOLERANT_DAMAGE=0`
/// to compare order values instead, which is safe but usually causes a
/// mid-scene insertion to damage everything painted after it. The diff only
/// runs at all when one of the experimental rendering features
/// (`GPUI_EXPERIMENTAL_PRESENT_SKIP`, `GPUI_EXPERIMENTAL_PARTIAL_RENDER`) is
/// enabled, and they are only worthwhile in combination with this one.
pub(crate) fn order_tolerant_damage() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("GPUI_EXPERIMENTAL_ORDER_TOLERANT_DAMAGE").map_or(true, |value| {
            value != "0"
                && !value.is_empty()
                && !value.eq_ignore_ascii_case("false")
                && !value.eq_ignore_ascii_case("off")
        })
    })
}

impl SceneDamage {
    /// Computes a conservative region of `next` that differs from `prev`.
    ///
    /// This may over-report but should not under-report. Both scenes must be
    /// finished (sorted).
    pub fn between(prev: &Scene, next: &Scene) -> SceneDamage {
        Self::between_with_order_tolerance(prev, next, order_tolerant_damage())
    }

    /// Like [`Self::between`], with the order-tolerance mode passed
    /// explicitly rather than read from the environment, so both modes can
    /// be tested deterministically.
    pub fn between_with_order_tolerance(
        prev: &Scene,
        next: &Scene,
        order_tolerant: bool,
    ) -> SceneDamage {
        if !prev.native_views.is_empty() || !next.native_views.is_empty() {
            return Self::Full;
        }
        let mut acc = DamageRects::default();
        let mut matched = Vec::new();
        let strict = !order_tolerant;

        // Kind ranks mirror `PrimitiveKind`'s declaration order, which is how
        // `BatchIterator` breaks draw-order ties across primitive types.
        diff_sequence(
            &prev.shadows,
            &next.shadows,
            0,
            |a, b| shadows_equal(a, b) && (!strict || a.order == b.order),
            |shadow| shadow.bounds,
            |shadow| shadow.order,
            &mut matched,
            &mut acc,
        );
        diff_sequence(
            &prev.quads,
            &next.quads,
            1,
            |a, b| quads_equal(a, b) && (!strict || a.order == b.order),
            |quad| quad.bounds,
            |quad| quad.order,
            &mut matched,
            &mut acc,
        );
        diff_sequence(
            &prev.paths,
            &next.paths,
            2,
            |a, b| paths_equal(a, b) && (!strict || a.order == b.order),
            |path| path.bounds,
            |path| path.order,
            &mut matched,
            &mut acc,
        );
        diff_sequence(
            &prev.underlines,
            &next.underlines,
            3,
            |a, b| underlines_equal(a, b) && (!strict || a.order == b.order),
            |underline| underline.bounds,
            |underline| underline.order,
            &mut matched,
            &mut acc,
        );
        diff_sequence(
            &prev.monochrome_sprites,
            &next.monochrome_sprites,
            4,
            |a, b| monochrome_sprites_equal(a, b) && (!strict || a.order == b.order),
            |sprite| sprite.transformation.transform_bounds(sprite.bounds),
            |sprite| sprite.order,
            &mut matched,
            &mut acc,
        );
        diff_sequence(
            &prev.subpixel_sprites,
            &next.subpixel_sprites,
            5,
            |a, b| subpixel_sprites_equal(a, b) && (!strict || a.order == b.order),
            |sprite| sprite.transformation.transform_bounds(sprite.bounds),
            |sprite| sprite.order,
            &mut matched,
            &mut acc,
        );
        diff_sequence(
            &prev.polychrome_sprites,
            &next.polychrome_sprites,
            6,
            |a, b| polychrome_sprites_equal(a, b) && (!strict || a.order == b.order),
            |sprite| sprite.bounds,
            |sprite| sprite.order,
            &mut matched,
            &mut acc,
        );

        damage_reordered_pairs(matched, &mut acc);

        // Surface contents (e.g. video frames) can't be compared cheaply, so
        // they are always treated as damaged in both frames.
        accumulate_surface_damage(&prev.surfaces, &mut acc);
        accumulate_surface_damage(&next.surfaces, &mut acc);

        if acc.is_empty() {
            SceneDamage::Unchanged
        } else {
            SceneDamage::Rects(acc)
        }
    }

    pub(crate) fn add(&mut self, bounds: Bounds<ScaledPixels>) {
        match self {
            Self::Full => (),
            Self::Rects(rects) => rects.add(bounds),
            Self::Unchanged => {
                let mut rects = DamageRects::default();
                rects.add(bounds);
                if !rects.is_empty() {
                    *self = Self::Rects(rects);
                }
            }
        }
    }

    /// Combines two damage regions into one that covers both, used to accumulate
    /// damage across frames that failed or skipped presentation.
    pub fn union(self, other: SceneDamage) -> SceneDamage {
        match (self, other) {
            (SceneDamage::Full, _) | (_, SceneDamage::Full) => SceneDamage::Full,
            (SceneDamage::Unchanged, damage) | (damage, SceneDamage::Unchanged) => damage,
            (SceneDamage::Rects(mut a), SceneDamage::Rects(b)) => {
                for rect in b.0 {
                    a.add(rect);
                }
                SceneDamage::Rects(a)
            }
        }
    }

    /// Whether the damage covers `point`.
    pub fn contains_point(&self, point: &Point<ScaledPixels>) -> bool {
        match self {
            SceneDamage::Full => true,
            SceneDamage::Rects(rects) => rects.contains_point(point),
            SceneDamage::Unchanged => false,
        }
    }
}

// The following comparisons intentionally ignore each primitive's `order`
// field: order values are assigned from a per-frame counter, so they are
// positional labels rather than content, and comparing them across frames
// makes any mid-scene insertion "change" every later primitive. Relative
// ordering between matched primitives is validated separately in
// `damage_reordered_pairs`.
//
// For types whose remaining fields all affect rendered output, equality is
// delegated to the derived `PartialEq` after normalizing `order`, so that new
// fields are automatically included in the comparison.

fn shadows_equal(a: &Shadow, b: &Shadow) -> bool {
    let mut b = *b;
    b.order = a.order;
    *a == b
}

fn underlines_equal(a: &Underline, b: &Underline) -> bool {
    let mut b = *b;
    b.order = a.order;
    *a == b
}

fn monochrome_sprites_equal(a: &MonochromeSprite, b: &MonochromeSprite) -> bool {
    let mut b = *b;
    b.order = a.order;
    *a == b
}

fn subpixel_sprites_equal(a: &SubpixelSprite, b: &SubpixelSprite) -> bool {
    let mut b = *b;
    b.order = a.order;
    *a == b
}

fn polychrome_sprites_equal(a: &PolychromeSprite, b: &PolychromeSprite) -> bool {
    let mut b = *b;
    b.order = a.order;
    *a == b
}

/// Quads compare loosely: a borderless quad's border color and style don't
/// affect any pixel, so differences in them are not damage.
fn quads_equal(a: &Quad, b: &Quad) -> bool {
    a.bounds == b.bounds
        && a.content_mask == b.content_mask
        && a.background == b.background
        && a.corner_radii == b.corner_radii
        && a.border_widths == b.border_widths
        && (!quad_has_border(a)
            || (a.border_style == b.border_style && a.border_color == b.border_color))
}

fn quad_has_border(quad: &Quad) -> bool {
    quad.border_widths.top.0 > 0.0
        || quad.border_widths.right.0 > 0.0
        || quad.border_widths.bottom.0 > 0.0
        || quad.border_widths.left.0 > 0.0
}

fn paths_equal(a: &PaintedPath, b: &PaintedPath) -> bool {
    a.paint == b.paint && a.bounds == b.bounds && a.tiles == b.tiles
}

fn accumulate_surface_damage(surfaces: &[PaintSurface], acc: &mut DamageRects) {
    for surface in surfaces {
        acc.add(surface.bounds.intersect(&surface.content_mask.bounds));
    }
}

/// A content-matched pair of primitives from consecutive frames. Keys encode
/// the primitive's position in each frame's global draw sequence.
struct MatchedPair {
    prev_key: u64,
    cur_key: u64,
    bounds: Bounds<ScaledPixels>,
}

/// Encodes a draw position: primary by `order`, ties broken by primitive kind,
/// mirroring `BatchIterator`'s `(order, kind)` sort.
fn draw_key(order: u32, kind_rank: u64) -> u64 {
    ((order as u64) << 3) | kind_rank
}

/// When a mismatch is found, how many elements may be skipped in total across
/// both sequences to find the next matching run before giving up and damaging
/// everything that remains (the common suffix is protected separately).
const RESYNC_LOOKAHEAD: usize = 64;

/// How many consecutive elements must match to accept a resync point,
/// avoiding coincidental alignments in scenes full of identical primitives.
/// Wrong alignments only over-report damage, so this is a precision knob, not
/// a correctness requirement.
const RESYNC_RUN: usize = 4;

/// Aligns `prev` and `cur` (each sorted by draw order) by content. Elements
/// that pair up contribute to `matched`; everything else is damaged. Matching
/// is monotone, so matched pairs always preserve their relative order within
/// one sequence.
fn diff_sequence<T>(
    prev: &[T],
    cur: &[T],
    kind_rank: u64,
    content_eq: impl Fn(&T, &T) -> bool,
    bounds_of: impl Fn(&T) -> Bounds<ScaledPixels>,
    order_of: impl Fn(&T) -> u32,
    matched: &mut Vec<MatchedPair>,
    acc: &mut DamageRects,
) {
    let record_match = |a: &T, b: &T, matched: &mut Vec<MatchedPair>| {
        matched.push(MatchedPair {
            prev_key: draw_key(order_of(a), kind_rank),
            cur_key: draw_key(order_of(b), kind_rank),
            bounds: bounds_of(b),
        });
    };

    // Trim the common suffix first so that a change region larger than the
    // resync lookahead doesn't cascade damage over the unchanged tail.
    let mut prev_end = prev.len();
    let mut cur_end = cur.len();
    while prev_end > 0 && cur_end > 0 && content_eq(&prev[prev_end - 1], &cur[cur_end - 1]) {
        prev_end -= 1;
        cur_end -= 1;
        record_match(&prev[prev_end], &cur[cur_end], matched);
    }
    let prev = &prev[..prev_end];
    let cur = &cur[..cur_end];

    let mut i = 0;
    let mut j = 0;
    loop {
        while i < prev.len() && j < cur.len() && content_eq(&prev[i], &cur[j]) {
            record_match(&prev[i], &cur[j], matched);
            i += 1;
            j += 1;
        }
        if i == prev.len() && j == cur.len() {
            return;
        }

        // Mismatch: find the smallest total skip that realigns the sequences.
        let mut resync = None;
        'search: for total_skip in 1..=RESYNC_LOOKAHEAD {
            for skip_prev in 0..=total_skip {
                let skip_cur = total_skip - skip_prev;
                if i + skip_prev > prev.len() || j + skip_cur > cur.len() {
                    continue;
                }
                if aligned(&prev[i + skip_prev..], &cur[j + skip_cur..], &content_eq) {
                    resync = Some((skip_prev, skip_cur));
                    break 'search;
                }
            }
        }
        match resync {
            Some((skip_prev, skip_cur)) => {
                for primitive in &prev[i..i + skip_prev] {
                    acc.add(bounds_of(primitive));
                }
                for primitive in &cur[j..j + skip_cur] {
                    acc.add(bounds_of(primitive));
                }
                i += skip_prev;
                j += skip_cur;
            }
            None => {
                for primitive in &prev[i..] {
                    acc.add(bounds_of(primitive));
                }
                for primitive in &cur[j..] {
                    acc.add(bounds_of(primitive));
                }
                return;
            }
        }
    }
}

/// Whether the heads of two sequences match well enough to accept a resync.
fn aligned<T>(prev: &[T], cur: &[T], content_eq: &impl Fn(&T, &T) -> bool) -> bool {
    let run = RESYNC_RUN.min(prev.len()).min(cur.len());
    if run == 0 {
        // Aligned only if both sequences are exhausted; otherwise the
        // remaining elements of the longer side still need damaging.
        return prev.is_empty() && cur.is_empty();
    }
    (0..run).all(|k| content_eq(&prev[k], &cur[k]))
}

/// Damages matched pairs whose relative draw order changed between frames.
///
/// Per-type matching preserves relative order within each type array, but a
/// primitive can still move relative to primitives of *other* types (e.g. a
/// quad rising above a sprite), which changes blending wherever they overlap.
/// Scanning all pairs in previous-frame draw order and flagging any whose
/// current-frame position sinks below an already-seen position catches every
/// such inversion; the changed pixels of an inverted pair lie within the
/// overlap of the two primitives, which is contained in the flagged one's
/// bounds.
fn damage_reordered_pairs(mut matched: Vec<MatchedPair>, acc: &mut DamageRects) {
    matched.sort_unstable_by_key(|pair| pair.prev_key);
    let mut running_max = 0;
    for pair in matched {
        if pair.cur_key < running_max {
            acc.add(pair.bounds);
        } else {
            running_max = pair.cur_key;
        }
    }
}
