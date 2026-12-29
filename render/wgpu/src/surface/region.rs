use crate::surface::target::BlendRegion;
use ruffle_render::matrix::Matrix;
use swf::{Rectangle, Twips};

/// The area that a surface covers, in pixels of the space that its commands are drawn in.
/// A blend layer only covers the part of that space which it draws to.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SurfaceRegion {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl SurfaceRegion {
    pub fn origin(&self) -> (i32, i32) {
        (self.x, self.y)
    }

    /// The matrix that makes a unit square cover this region.
    pub fn matrix(&self) -> Matrix {
        Matrix {
            tx: Twips::from_pixels_i32(self.x),
            ty: Twips::from_pixels_i32(self.y),
            ..Matrix::scale(self.width as f32, self.height as f32)
        }
    }

    /// This region relative to `parent`, which contains it.
    pub fn within(&self, parent: &Self) -> BlendRegion {
        BlendRegion {
            x: (self.x - parent.x) as u32,
            y: (self.y - parent.y) as u32,
            width: self.width,
            height: self.height,
        }
    }

    /// The part of this region that may be affected by something that's drawn within
    /// `bounds`, or `None` if it isn't visible at all.
    pub fn visible_part(&self, bounds: &Rectangle<Twips>) -> Option<Self> {
        if !bounds.is_valid() {
            return Some(*self);
        }
        let (x, width) = Self::visible_range(self.x, self.width, bounds.x_min, bounds.x_max)?;
        let (y, height) = Self::visible_range(self.y, self.height, bounds.y_min, bounds.y_max)?;
        Some(Self {
            x,
            y,
            width,
            height,
        })
    }

    /// One dimension of `visible_part`: its start and size.
    fn visible_range(start: i32, size: u32, min: Twips, max: Twips) -> Option<(i32, u32)> {
        /// Anti-aliasing, bitmap smoothing, and pixel snapping
        /// can all draw slightly outside of the bounds.
        const PADDING: i32 = 2;

        let end = start + size as i32;
        let min = (min.to_pixels().floor() as i32)
            .saturating_sub(PADDING)
            .clamp(start, end);
        let max = (max.to_pixels().ceil() as i32)
            .saturating_add(PADDING)
            .clamp(start, end);
        (min < max).then_some((min, (max - min) as u32))
    }

    /// The area that a layer should cover, if everything visible in it is within `part`.
    ///
    /// Animated content changes size all the time. Rounding the size of its layer up
    /// lets it use the same textures as before.
    pub fn layer_for(&self, part: &Self) -> Self {
        const ROUND_TO: u32 = 32;

        let round = |start: i32, size: u32, part_start: i32, part_size: u32| {
            let layer_size = part_size.next_multiple_of(ROUND_TO).min(size);
            // Rounded up, it could reach past the end.
            let last_start = start + (size - layer_size) as i32;
            (part_start.min(last_start), layer_size)
        };
        let (x, width) = round(self.x, self.width, part.x, part.width);
        let (y, height) = round(self.y, self.height, part.y, part.height);
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SURFACE: SurfaceRegion = SurfaceRegion {
        x: 100,
        y: 50,
        width: 200,
        height: 40,
    };

    fn layer(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> Option<SurfaceRegion> {
        let part = SURFACE.visible_part(&Rectangle {
            x_min: Twips::from_pixels(x_min),
            x_max: Twips::from_pixels(x_max),
            y_min: Twips::from_pixels(y_min),
            y_max: Twips::from_pixels(y_max),
        })?;
        Some(SURFACE.layer_for(&part))
    }

    #[test]
    fn layer_covers_bounds_and_padding() {
        // 118 to 153 needs 35 pixels, and 53 to 87 needs 34, but only 40 are available.
        let region = layer(120.5, 150.5, 55.0, 85.0).unwrap();
        assert_eq!((region.x, region.width), (118, 64));
        assert_eq!((region.y, region.height), (50, 40));
        assert_eq!(region.within(&SURFACE).x, 18);
    }

    #[test]
    fn layer_stays_within_surface() {
        let region = layer(290.0, 400.0, -500.0, 60.0).unwrap();
        assert_eq!((region.x, region.width), (268, 32));
        assert_eq!((region.y, region.height), (50, 32));
    }

    #[test]
    fn layer_outside_of_surface() {
        assert_eq!(layer(0.0, 90.0, 60.0, 70.0), None);
        assert_eq!(layer(120.0, 130.0, 95.0, 99.0), None);
    }

    #[test]
    fn layer_without_bounds_covers_surface() {
        assert_eq!(SURFACE.visible_part(&Rectangle::INVALID), Some(SURFACE));
        assert_eq!(SURFACE.layer_for(&SURFACE), SURFACE);
    }
}
