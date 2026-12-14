//! Compare the recorded paint operations, before batching assigns draw orders.
//! An insertion can shift many draw orders without changing those pixels.

use super::{MonochromeSprite, PaintOperation, Primitive, Scene};
use crate::{Bounds, Point, Quad, ScaledPixels};

/// The region of the framebuffer that changed between two frames.
#[derive(Clone, Copy, Debug)]
pub enum SceneDamage {
    /// Everything must be redrawn (e.g. the previous contents are invalid).
    Full,
    /// One bounding rectangle covers all changes, in device pixels.
    Rects(DamageRects),
    /// Nothing changed; the frame's presentation can be skipped.
    Unchanged,
}

/// The bounding rectangle of all changed pixels.
#[derive(Clone, Copy, Debug, Default)]
pub struct DamageRects(Bounds<ScaledPixels>);

impl DamageRects {
    /// The damaged area, rounded out to whole device pixels.
    pub fn bounds(&self) -> Bounds<ScaledPixels> {
        self.0
    }

    /// The damaged rectangle, or an empty slice if there is no damage.
    pub fn as_slice(&self) -> &[Bounds<ScaledPixels>] {
        if self.0.is_empty() {
            &[]
        } else {
            std::slice::from_ref(&self.0)
        }
    }

    /// Whether the damaged rectangle contains `point`.
    pub fn contains_point(&self, point: &Point<ScaledPixels>) -> bool {
        self.0.contains(point)
    }
}

impl SceneDamage {
    /// Computes a conservative region of `next` that differs from `prev`.
    /// Both scenes must be finished.
    pub fn between(prev: &Scene, next: &Scene) -> Self {
        if !prev.native_views.is_empty() || !next.native_views.is_empty() {
            return Self::Full;
        }

        let mut damage = Self::Unchanged;
        damage.diff_operations(&prev.paint_operations, &next.paint_operations);

        // Animation moves the sorted sprites, not the recorded operations. A
        // rebuild can reset or remove a sprite before its next animation tick.
        if !matches!(damage, Self::Unchanged) || !animated_sprites(prev).eq(animated_sprites(next))
        {
            for sprite in animated_sprites(prev).chain(animated_sprites(next)) {
                damage.add(Primitive::MonochromeSprite(*sprite).clipped_bounds());
            }
        }

        damage
    }

    /// Draw orders are no longer part of the diff, regardless of `order_tolerant`.
    #[deprecated(note = "Use SceneDamage::between instead")]
    pub fn between_with_order_tolerance(prev: &Scene, next: &Scene, _order_tolerant: bool) -> Self {
        Self::between(prev, next)
    }

    pub(crate) fn add(&mut self, bounds: Bounds<ScaledPixels>) {
        if bounds.is_empty()
            || !bounds.origin.x.0.is_finite()
            || !bounds.origin.y.0.is_finite()
            || !bounds.size.width.0.is_finite()
            || !bounds.size.height.0.is_finite()
        {
            return;
        }
        let rect = Bounds::from_corners(
            bounds.origin.map(|p| p.floor()),
            bounds.bottom_right().map(|p| p.ceil()),
        );
        *self = self.union(Self::Rects(DamageRects(rect)));
    }

    /// Combines two damage regions into one that covers both, used to accumulate
    /// damage across frames that failed or skipped presentation.
    pub fn union(self, other: SceneDamage) -> SceneDamage {
        match (self, other) {
            (SceneDamage::Full, _) | (_, SceneDamage::Full) => SceneDamage::Full,
            (SceneDamage::Unchanged, damage) | (damage, SceneDamage::Unchanged) => damage,
            (SceneDamage::Rects(a), SceneDamage::Rects(b)) => {
                SceneDamage::Rects(DamageRects(a.0.join(&b.0)))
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

    fn diff_operations(&mut self, prev: &[PaintOperation], next: &[PaintOperation]) {
        let prefix = prev
            .iter()
            .zip(next)
            .take_while(|(a, b)| operations_equal(a, b))
            .count();
        let (mut prev, mut next) = (&prev[prefix..], &next[prefix..]);
        let suffix = common_suffix(prev, next);
        prev = &prev[..prev.len() - suffix];
        next = &next[..next.len() - suffix];
        while !prev.is_empty() && !next.is_empty() {
            if operations_equal(&prev[0], &next[0]) {
                prev = &prev[1..];
                next = &next[1..];
                continue;
            }
            let (removed, inserted) = resync(prev, next);
            self.add_operations(&prev[..removed]);
            self.add_operations(&next[..inserted]);
            prev = &prev[removed..];
            next = &next[inserted..];
        }
        self.add_operations(prev);
        self.add_operations(next);
    }

    fn add_operations(&mut self, operations: &[PaintOperation]) {
        for operation in operations {
            if let PaintOperation::Primitive(primitive) = operation {
                self.add(primitive.clipped_bounds());
            }
        }
    }
}

fn animated_sprites(scene: &Scene) -> impl Iterator<Item = &MonochromeSprite> {
    scene
        .animations
        .iter()
        .map(|animation| &scene.monochrome_sprites[animation.sprite_index])
}

// Only trim complete layers. Matching an end marker without its start can
// hide a change in which primitives share a layer (and thus their draw order).
fn common_suffix(prev: &[PaintOperation], next: &[PaintOperation]) -> usize {
    let mut depth = 0;
    let mut suffix = 0;
    for (index, (a, b)) in prev.iter().rev().zip(next.iter().rev()).enumerate() {
        if !operations_equal(a, b) {
            break;
        }
        match a {
            PaintOperation::EndLayer => depth += 1,
            PaintOperation::StartLayer => depth -= 1,
            PaintOperation::Primitive(_) => {}
        }
        if depth == 0 {
            suffix = index + 1;
        }
    }
    suffix
}

// Skip primitives within a layer, or a whole layer. Never skip an end marker
// by itself: it must match the end of the layer we entered on the other side.
fn resync(prev: &[PaintOperation], next: &[PaintOperation]) -> (usize, usize) {
    fn lookahead(ops: &[PaintOperation], target: &PaintOperation) -> Option<usize> {
        const LOOKAHEAD: usize = 32;
        for (index, op) in ops.iter().take(LOOKAHEAD + 1).enumerate() {
            if index > 0 && operations_equal(op, target) {
                return Some(index);
            }
            if !matches!(op, PaintOperation::Primitive(_)) {
                break;
            }
        }
        None
    }

    let removed = lookahead(prev, &next[0]);
    let inserted = lookahead(next, &prev[0]);
    match (removed, inserted) {
        (Some(r), Some(i)) if i < r => (0, i),
        (Some(r), _) => (r, 0),
        (_, Some(i)) => (0, i),
        _ => match (&prev[0], &next[0]) {
            (PaintOperation::StartLayer, _) => (layer_len(prev), 0),
            (_, PaintOperation::StartLayer) => (0, layer_len(next)),
            (PaintOperation::EndLayer, _) => (0, 1),
            (_, PaintOperation::EndLayer) => (1, 0),
            _ => (1, 1),
        },
    }
}

fn layer_len(ops: &[PaintOperation]) -> usize {
    let mut depth = 0;
    for (index, op) in ops.iter().enumerate() {
        match op {
            PaintOperation::StartLayer => depth += 1,
            PaintOperation::EndLayer => depth -= 1,
            PaintOperation::Primitive(_) => {}
        }
        if depth == 0 {
            return index + 1;
        }
    }
    unreachable!("finished scene has balanced layers")
}

fn operations_equal(a: &PaintOperation, b: &PaintOperation) -> bool {
    match (a, b) {
        (PaintOperation::StartLayer, PaintOperation::StartLayer)
        | (PaintOperation::EndLayer, PaintOperation::EndLayer) => true,
        (PaintOperation::Primitive(a), PaintOperation::Primitive(b)) => match (a, b) {
            (Primitive::Shadow(a), Primitive::Shadow(b)) => a == b,
            (Primitive::Quad(a), Primitive::Quad(b)) => quads_equal(a, b),
            (Primitive::Path(a), Primitive::Path(b)) => a == b,
            (Primitive::Underline(a), Primitive::Underline(b)) => a == b,
            (Primitive::MonochromeSprite(a), Primitive::MonochromeSprite(b)) => a == b,
            (Primitive::SubpixelSprite(a), Primitive::SubpixelSprite(b)) => a == b,
            (Primitive::PolychromeSprite(a), Primitive::PolychromeSprite(b)) => a == b,
            // External surfaces may have new pixels even when their metadata matches.
            _ => false,
        },
        _ => false,
    }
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
