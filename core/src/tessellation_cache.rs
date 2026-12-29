use ruffle_render::backend::ShapeHandle;
use swf::{Shape, ShapeRecord};

/// The scale ratio threshold beyond which a graphic or a drawing will be retessellated.
const RETESSELLATION_SCALE_THRESHOLD: f32 = 2.0;

/// The same threshold for shapes with lines that are thinner than a pixel.
///
/// Such lines are widened to exactly one pixel at the scale they're tessellated for, so drawing
/// them at another scale makes them thicker or thinner by the ratio of the two.
const HAIRLINE_SCALE_THRESHOLD: f32 = 1.1;

/// The maximum number of retessellated shapes to cache per original shape.
const RETESSELLATION_CACHE_SIZE: usize = 4;

/// The same maximum for shapes with lines that are thinner than a pixel. Their entries are closer
/// together, and this many of them span about the range of scales that one entry spans otherwise.
/// This way, objects that keep growing and shrinking aren't retessellated over and over.
const HAIRLINE_CACHE_SIZE: usize = 8;

/// A cache for tessellated shapes at different scales, using a simple LRU eviction policy.
/// (The first entry is the least recently used one, the last entry the most recently used one.)
///
/// The cache stores a limited number of entries, and when it is full, the least recently
/// used entry is evicted to make room for new entries.
///
/// This is used to avoid retessellating shapes at similar scales multiple times, which can be expensive.
#[derive(Clone, Debug)]
pub(crate) struct TessellationCache {
    entries: Vec<(f32, ShapeHandle)>,

    /// The scale below which the shape's thinnest line is thinner than a pixel,
    /// or zero if the shape has no lines.
    hairline_scale: f32,
}

impl TessellationCache {
    /// Creates a new, empty tessellation cache for the given shape.
    pub(crate) fn new(shape: &Shape) -> Self {
        Self::with_hairline_scale(hairline_scale(shape))
    }

    fn with_hairline_scale(hairline_scale: f32) -> Self {
        Self {
            entries: Vec::new(),
            hairline_scale,
        }
    }

    /// Finds the cached shape handle with the closest scale to the target scale.
    ///
    /// If the closest scale is NOT within the retessellation threshold,
    /// then `None` is returned, indicating that the shape should be retessellated at the target scale.
    pub(crate) fn find_near_and_touch(&mut self, target_scale: f32) -> Option<ShapeHandle> {
        let mut best_index = None;
        let mut best_ratio = f32::INFINITY;

        for (index, (cached_scale, _)) in self.entries.iter().enumerate() {
            // Lines that are at least a pixel wide at both scales are drawn at their own width.
            let threshold = if target_scale.min(*cached_scale) < self.hairline_scale {
                HAIRLINE_SCALE_THRESHOLD
            } else {
                RETESSELLATION_SCALE_THRESHOLD
            };

            // How far the scales are apart, whichever of them is larger.
            let ratio = if target_scale == *cached_scale {
                1.0
            } else {
                (target_scale / cached_scale).max(cached_scale / target_scale)
            };

            if ratio <= threshold && ratio < best_ratio {
                best_ratio = ratio;
                best_index = Some(index);
            }
        }

        // If we found a suitable cached entry, move it to the most recently used position.
        best_index.map(|index| self.touch_entry(index))
    }

    /// Inserts a new cached shape handle with the given scale.
    ///
    /// If the cache is full, the least recently used entry will be evicted to make room for the new entry.
    /// We assume that the caller has already checked that the new entry is not too similar to existing entries.
    pub(crate) fn insert(&mut self, scale: f32, handle: ShapeHandle) {
        let max_len = if scale < self.hairline_scale {
            HAIRLINE_CACHE_SIZE
        } else {
            RETESSELLATION_CACHE_SIZE
        };

        if self.entries.len() >= max_len {
            self.entries.drain(..=self.entries.len() - max_len);
        }

        self.entries.push((scale, handle));
    }

    /// Returns the number of cached entries currently stored in the cache.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Moves the entry at the given index to the most recently used position and returns its shape handle.
    fn touch_entry(&mut self, index: usize) -> ShapeHandle {
        self.entries[index..].rotate_left(1);
        let (_, handle) = self
            .entries
            .last()
            .expect("tessellation cache entry exists");
        handle.clone()
    }
}

/// Returns the scale below which the thinnest line of a shape is thinner than a pixel,
/// or zero if the shape has no lines.
fn hairline_scale(shape: &Shape) -> f32 {
    let changed_styles = shape.shape.iter().filter_map(|record| match record {
        ShapeRecord::StyleChange(change) => change.new_styles.as_ref(),
        _ => None,
    });

    std::iter::once(&shape.styles)
        .chain(changed_styles)
        .flat_map(|styles| &styles.line_styles)
        .map(|style| 1.0 / style.width().to_pixels() as f32)
        .fold(0.0, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::backend::ShapeHandleImpl;
    use std::sync::Arc;
    use swf::{LineStyle, ShapeFlag, ShapeStyles, StyleChangeData, Twips};

    #[derive(Debug)]
    struct TestHandle;

    impl ShapeHandleImpl for TestHandle {}

    fn cache(hairline_scale: f32, scales: &[f32]) -> TessellationCache {
        let mut cache = TessellationCache::with_hairline_scale(hairline_scale);
        for scale in scales {
            cache.insert(*scale, ShapeHandle(Arc::new(TestHandle)));
        }
        cache
    }

    /// The scale of the entry that is used to draw at the given scale.
    fn used(cache: &mut TessellationCache, scale: f32) -> Option<f32> {
        cache.find_near_and_touch(scale)?;
        cache.entries.last().map(|(scale, _)| *scale)
    }

    fn styles(widths: &[f64]) -> ShapeStyles {
        ShapeStyles {
            fill_styles: Vec::new(),
            line_styles: widths
                .iter()
                .map(|width| LineStyle::new().with_width(Twips::from_pixels(*width)))
                .collect(),
        }
    }

    fn shape(widths: &[f64], changed_widths: &[f64]) -> Shape {
        Shape {
            version: 4,
            id: 1,
            shape_bounds: Default::default(),
            edge_bounds: Default::default(),
            flags: ShapeFlag::empty(),
            styles: styles(widths),
            shape: vec![ShapeRecord::StyleChange(Box::new(StyleChangeData {
                move_to: None,
                fill_style_0: None,
                fill_style_1: None,
                line_style: None,
                new_styles: Some(styles(changed_widths)),
            }))],
        }
    }

    #[test]
    fn thinnest_line_of_all_styles_counts() {
        assert_eq!(hairline_scale(&shape(&[], &[])), 0.0);
        assert_eq!(hairline_scale(&shape(&[2.0, 4.0], &[])), 0.5);
        assert_eq!(hairline_scale(&shape(&[2.0], &[0.25])), 4.0);
        assert_eq!(hairline_scale(&shape(&[0.0], &[1.0])), f32::INFINITY);
    }

    #[test]
    fn shapes_without_hairlines_are_reused_up_to_twice_the_scale() {
        for hairline_scale in [0.0, 0.5] {
            let mut cache = cache(hairline_scale, &[1.0]);
            assert_eq!(used(&mut cache, 2.0), Some(1.0));
            assert_eq!(used(&mut cache, 0.5), Some(1.0));
            assert_eq!(used(&mut cache, 2.1), None);
            assert_eq!(used(&mut cache, 0.45), None);
        }
    }

    #[test]
    fn hairlines_are_only_reused_at_almost_the_same_scale() {
        let mut cache = cache(20.0, &[1.0]);
        assert_eq!(used(&mut cache, 1.05), Some(1.0));
        assert_eq!(used(&mut cache, 0.95), Some(1.0));
        assert_eq!(used(&mut cache, 1.2), None);
        assert_eq!(used(&mut cache, 0.8), None);
    }

    #[test]
    fn a_line_counts_as_a_hairline_if_it_is_one_at_either_scale() {
        // The line is one pixel wide at a scale of 1.5.
        let mut cache = cache(1.5, &[1.0]);
        assert_eq!(used(&mut cache, 1.9), None);
        cache.insert(1.9, ShapeHandle(Arc::new(TestHandle)));
        assert_eq!(used(&mut cache, 3.0), Some(1.9));
        assert_eq!(used(&mut cache, 1.4), None);
    }

    #[test]
    fn a_scale_of_zero_is_only_tessellated_once() {
        for hairline_scale in [0.0, f32::INFINITY] {
            let mut cache = cache(hairline_scale, &[1.0]);
            assert_eq!(used(&mut cache, 0.0), None);
            cache.insert(0.0, ShapeHandle(Arc::new(TestHandle)));
            assert_eq!(used(&mut cache, 0.0), Some(0.0));
            assert_eq!(used(&mut cache, 1.0), Some(1.0));
        }
    }

    #[test]
    fn the_closest_scale_is_used() {
        let mut cache = cache(0.0, &[1.0, 3.0]);
        assert_eq!(used(&mut cache, 1.6), Some(1.0));
        assert_eq!(used(&mut cache, 1.8), Some(3.0));
    }

    #[test]
    fn the_least_recently_used_entry_is_evicted() {
        let mut cache = cache(0.0, &[1.0, 4.0, 16.0, 64.0]);
        assert_eq!(used(&mut cache, 1.0), Some(1.0));
        cache.insert(256.0, ShapeHandle(Arc::new(TestHandle)));
        assert_eq!(cache.len(), RETESSELLATION_CACHE_SIZE);
        assert_eq!(used(&mut cache, 4.0), None);
        assert_eq!(used(&mut cache, 1.0), Some(1.0));
    }

    #[test]
    fn shapes_with_hairlines_keep_more_entries() {
        let scales: Vec<f32> = (0..20).map(|step| 1.2_f32.powi(step)).collect();
        let mut cache = cache(f32::INFINITY, &scales);
        assert_eq!(cache.len(), HAIRLINE_CACHE_SIZE);
        assert_eq!(used(&mut cache, scales[11]), None);
        assert_eq!(used(&mut cache, scales[12]), Some(scales[12]));
    }
}
