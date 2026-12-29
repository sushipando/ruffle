//! Reorders commands, so that complex blends can be drawn together.
//!
//! A complex blend reads what's below it, so everything before it has to be drawn and
//! resolved first, in a render pass of its own. Content that uses many of them, such as for
//! shading the parts of an object, needs that many passes over the whole target.
//!
//! But commands that don't overlap can be drawn in any order. So the commands are divided
//! into waves: everything that only depends on earlier waves is drawn first, and then all
//! complex blends that only depend on that. Those don't overlap each other, so they can
//! all read the same backdrop, and be drawn in the same pass.
//!
//! Only commands that don't overlap ever swap places, so the result is the same.

use crate::blend::BlendType;
use crate::mesh::as_mesh;
use crate::surface::region::SurfaceRegion;
use ruffle_render::commands::{Command, CommandList, RenderBlendMode};
use ruffle_render::matrix::Matrix;
use ruffle_render::transform::Transform;
use std::ops::Range;
use swf::{Rectangle, Twips};

/// Overlaps are only checked for cells of this many pixels.
const CELL_SIZE: i32 = 32;

/// The cells that something may draw to.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cells {
    columns: Range<usize>,
    rows: Range<usize>,
}

impl Cells {
    const NONE: Self = Self {
        columns: 0..0,
        rows: 0..0,
    };

    fn is_empty(&self) -> bool {
        self.columns.is_empty() || self.rows.is_empty()
    }

    fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let union = |a: Range<usize>, b: Range<usize>| a.start.min(b.start)..a.end.max(b.end);
        Self {
            columns: union(self.columns, other.columns),
            rows: union(self.rows, other.rows),
        }
    }
}

struct Grid {
    region: SurfaceRegion,
    columns: usize,

    /// For every cell, the first wave that commands which touch it may still be added to.
    first_wave: Vec<usize>,
}

impl Grid {
    fn new(region: SurfaceRegion) -> Self {
        let columns = region.width.div_ceil(CELL_SIZE as u32) as usize;
        let rows = region.height.div_ceil(CELL_SIZE as u32) as usize;
        Self {
            region,
            columns,
            first_wave: vec![0; columns * rows],
        }
    }

    fn cells(&self, bounds: &Rectangle<Twips>) -> Cells {
        match self.region.visible_part(bounds) {
            Some(part) => {
                let range = |start: u32, size: u32| {
                    let cell_size = CELL_SIZE as u32;
                    (start / cell_size) as usize..(start + size).div_ceil(cell_size) as usize
                };
                let part = part.within(&self.region);
                Cells {
                    columns: range(part.x, part.width),
                    rows: range(part.y, part.height),
                }
            }
            None => Cells::NONE,
        }
    }

    fn first_wave(&self, cells: &Cells) -> usize {
        cells
            .rows
            .clone()
            .flat_map(|row| &self.first_wave[row * self.columns..][cells.columns.clone()])
            .copied()
            .max()
            .unwrap_or(0)
    }

    fn set_first_wave(&mut self, cells: &Cells, wave: usize) {
        for row in cells.rows.clone() {
            self.first_wave[row * self.columns..][cells.columns.clone()].fill(wave);
        }
    }
}

enum Kind {
    /// Draws to these cells.
    Draw(Cells),

    /// A complex blend, which reads and draws to these cells.
    ComplexBlend(Cells),

    /// Could draw anywhere, so nothing can swap places with it.
    Barrier,
}

/// The bounds of a rectangle, in pixels, that's transformed by a matrix.
fn transformed_bounds(matrix: &Matrix, x: Range<f32>, y: Range<f32>) -> Rectangle<Twips> {
    // Only rounds the result to twips, as rounding before could be off by a lot if it's enlarged.
    let range = |scale_x: f32, scale_y: f32, offset: Twips| {
        let (x0, x1) = (scale_x * x.start, scale_x * x.end);
        let (y0, y1) = (scale_y * y.start, scale_y * y.end);
        let min = x0.min(x1) + y0.min(y1);
        let max = x0.max(x1) + y0.max(y1);
        (
            offset + Twips::from_pixels(f64::from(min)),
            offset + Twips::from_pixels(f64::from(max)),
        )
    };
    let (x_min, x_max) = range(matrix.a, matrix.c, matrix.tx);
    let (y_min, y_max) = range(matrix.b, matrix.d, matrix.ty);
    Rectangle {
        x_min,
        x_max,
        y_min,
        y_max,
    }
}

fn is_flat(transform: &Transform) -> bool {
    transform.tz == 0.0
}

fn is_complex(blend_mode: &RenderBlendMode) -> bool {
    matches!(
        BlendType::from(blend_mode.clone()),
        BlendType::Complex(_) | BlendType::Shader(_)
    )
}

fn kind_of(command: &Command, grid: &Grid) -> Kind {
    match command {
        Command::RenderShape { shape, transform } if is_flat(transform) => {
            Kind::Draw(match &as_mesh(shape).bounds {
                Some((x, y)) => {
                    grid.cells(&transformed_bounds(&transform.matrix, x.clone(), y.clone()))
                }
                None => Cells::NONE,
            })
        }
        Command::RenderBitmap {
            transform, region, ..
        } if is_flat(transform) => Kind::Draw(grid.cells(&transformed_bounds(
            &transform.matrix,
            0.0..region.width() as f32,
            0.0..region.height() as f32,
        ))),
        Command::DrawRect { matrix, .. }
        | Command::DrawLine { matrix, .. }
        | Command::DrawLineRect { matrix, .. } => {
            Kind::Draw(grid.cells(&transformed_bounds(matrix, 0.0..1.0, 0.0..1.0)))
        }
        Command::BlendBounded {
            blend_mode, bounds, ..
        } if bounds.is_valid() => {
            let cells = grid.cells(bounds);
            if is_complex(blend_mode) {
                Kind::ComplexBlend(cells)
            } else {
                Kind::Draw(cells)
            }
        }
        _ => Kind::Barrier,
    }
}

/// Commands that have to stay together: either a single one, or a mask with everything it's
/// applied to, which leaves the stencil buffer as it was.
struct Unit {
    commands: Vec<Command>,
    kind: Kind,
}

fn units(commands: Vec<Command>, grid: &Grid) -> Vec<Unit> {
    let mut units = Vec::with_capacity(commands.len());
    let mut masked: Option<Unit> = None;
    let mut mask_depth = 0;
    for command in commands {
        let kind = match command {
            Command::PushMask => {
                mask_depth += 1;
                Kind::Draw(Cells::NONE)
            }
            Command::PopMask => {
                mask_depth -= 1;
                Kind::Draw(Cells::NONE)
            }
            Command::ActivateMask | Command::DeactivateMask => Kind::Draw(Cells::NONE),
            _ => kind_of(&command, grid),
        };
        if let Some(unit) = &mut masked {
            unit.commands.push(command);
            unit.kind = match (std::mem::replace(&mut unit.kind, Kind::Barrier), kind) {
                (Kind::Draw(a), Kind::Draw(b) | Kind::ComplexBlend(b)) => Kind::Draw(a.union(b)),
                _ => Kind::Barrier,
            };
        } else {
            masked = Some(Unit {
                commands: vec![command],
                kind,
            });
        }
        if mask_depth == 0 {
            units.extend(masked.take());
        }
    }
    // An unfinished mask, which also affects what's drawn after it.
    units.extend(masked.map(|unit| Unit {
        kind: Kind::Barrier,
        ..unit
    }));
    units
}

/// Reorders the commands that are drawn to a target which covers `region`,
/// so that complex blends that can be drawn together follow each other.
pub fn schedule(commands: CommandList, region: SurfaceRegion) -> CommandList {
    let complex_blends = commands
        .commands
        .iter()
        .filter(|command| {
            matches!(command, Command::BlendBounded { blend_mode, .. } if is_complex(blend_mode))
        })
        .count();
    if complex_blends < 2 {
        return commands;
    }

    let mut grid = Grid::new(region);
    let units = units(commands.commands, &grid);

    #[derive(Default)]
    struct Wave {
        draws: Vec<Unit>,
        complex_blends: Vec<Unit>,
    }
    let mut waves = vec![Wave::default()];
    // The first wave that anything may still be added to, because of the last barrier.
    let mut first_wave = 0;
    for unit in units {
        let wave = match &unit.kind {
            Kind::Draw(cells) => {
                let wave = grid.first_wave(cells).max(first_wave);
                grid.set_first_wave(cells, wave);
                wave
            }
            Kind::ComplexBlend(cells) => {
                let wave = grid.first_wave(cells).max(first_wave);
                // What's drawn on top of it has to wait until it's drawn.
                grid.set_first_wave(cells, wave + 1);
                wave
            }
            Kind::Barrier => {
                if waves
                    .last()
                    .is_some_and(|wave| !wave.complex_blends.is_empty())
                {
                    waves.push(Wave::default());
                }
                first_wave = waves.len() - 1;
                first_wave
            }
        };
        if wave == waves.len() {
            waves.push(Wave::default());
        }
        let wave = &mut waves[wave];
        if let Kind::ComplexBlend(_) = unit.kind {
            wave.complex_blends.push(unit);
        } else {
            wave.draws.push(unit);
        }
    }

    let mut result = CommandList::new();
    result.commands = waves
        .into_iter()
        .flat_map(|wave| wave.draws.into_iter().chain(wave.complex_blends))
        .flat_map(|unit| unit.commands)
        .collect();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruffle_render::commands::CommandHandler;
    use swf::{BlendMode, Color};

    const REGION: SurfaceRegion = SurfaceRegion {
        x: -64,
        y: 0,
        width: 640,
        height: 64,
    };

    fn bounds(x: i32) -> Rectangle<Twips> {
        Rectangle {
            x_min: Twips::from_pixels_i32(x),
            x_max: Twips::from_pixels_i32(x + 20),
            y_min: Twips::from_pixels_i32(10),
            y_max: Twips::from_pixels_i32(20),
        }
    }

    fn draw(commands: &mut CommandList, x: i32) {
        commands.draw_rect(Color::WHITE, Matrix::create_box_from_rectangle(&bounds(x)));
    }

    fn blend(commands: &mut CommandList, mode: BlendMode, x: i32) {
        let mut layer = CommandList::new();
        draw(&mut layer, x);
        commands.blend_bounded(layer, RenderBlendMode::Builtin(mode), bounds(x));
    }

    /// Describes the commands: `d` for a rectangle, `o` for an overlay, `n` for a normal blend,
    /// and `u` for a blend without bounds, with where they are. Masks are brackets.
    fn describe(commands: &CommandList) -> String {
        let position = |x: Twips| x.to_pixels() as i32;
        let describe = |command: &Command| match command {
            Command::DrawRect { matrix, .. } => format!("d{}", position(matrix.tx)),
            Command::BlendBounded {
                blend_mode, bounds, ..
            } => {
                let name = if is_complex(blend_mode) { "o" } else { "n" };
                format!("{name}{}", position(bounds.x_min))
            }
            Command::Blend(..) => "u".to_string(),
            Command::PushMask => "[".to_string(),
            Command::ActivateMask => "|".to_string(),
            Command::DeactivateMask => "|".to_string(),
            Command::PopMask => "]".to_string(),
            _ => "?".to_string(),
        };
        let descriptions: Vec<_> = commands.commands.iter().map(describe).collect();
        descriptions.join(" ")
    }

    #[test]
    fn bounds_of_transformed_rectangle() {
        let matrix = Matrix {
            a: 0.0,
            b: 100.0,
            c: -100.0,
            d: 0.0,
            tx: Twips::from_pixels_i32(5),
            ty: Twips::from_pixels_i32(7),
        };
        assert_eq!(
            transformed_bounds(&matrix, 0.01..1.0, 2.0..3.0),
            Rectangle {
                x_min: Twips::from_pixels_i32(-295),
                x_max: Twips::from_pixels_i32(-195),
                y_min: Twips::from_pixels_i32(8),
                y_max: Twips::from_pixels_i32(107),
            }
        );
    }

    #[test]
    fn separate_blends_are_drawn_together() {
        let mut commands = CommandList::new();
        for x in [0, 100, 200] {
            draw(&mut commands, x);
            blend(&mut commands, BlendMode::Overlay, x);
        }
        let result = schedule(commands, REGION);
        assert_eq!(describe(&result), "d0 d100 d200 o0 o100 o200");
    }

    #[test]
    fn overlapping_commands_keep_their_order() {
        let mut commands = CommandList::new();
        draw(&mut commands, 0);
        blend(&mut commands, BlendMode::Overlay, 0);
        blend(&mut commands, BlendMode::Overlay, 10);
        draw(&mut commands, 5);
        draw(&mut commands, 200);
        blend(&mut commands, BlendMode::Overlay, 200);
        blend(&mut commands, BlendMode::Normal, 200);
        let result = schedule(commands, REGION);
        assert_eq!(describe(&result), "d0 d200 o0 o200 n200 o10 d5");
    }

    #[test]
    fn nothing_swaps_places_with_unbounded_commands() {
        let mut commands = CommandList::new();
        blend(&mut commands, BlendMode::Overlay, 0);
        commands.blend(
            CommandList::new(),
            RenderBlendMode::Builtin(BlendMode::Alpha),
        );
        draw(&mut commands, 100);
        blend(&mut commands, BlendMode::Overlay, 200);
        let result = schedule(commands, REGION);
        assert_eq!(describe(&result), "o0 u d100 o200");
    }

    #[test]
    fn masks_stay_with_their_contents() {
        let mut commands = CommandList::new();
        blend(&mut commands, BlendMode::Overlay, 0);
        commands.push_mask();
        draw(&mut commands, 100);
        commands.activate_mask();
        blend(&mut commands, BlendMode::Overlay, 100);
        commands.deactivate_mask();
        draw(&mut commands, 100);
        commands.pop_mask();
        blend(&mut commands, BlendMode::Overlay, 200);
        let result = schedule(commands, REGION);
        assert_eq!(describe(&result), "[ d100 | o100 | d100 ] o0 o200");
    }

    #[test]
    fn invisible_commands_are_kept() {
        let mut commands = CommandList::new();
        blend(&mut commands, BlendMode::Overlay, -500);
        blend(&mut commands, BlendMode::Overlay, 0);
        draw(&mut commands, 5000);
        let result = schedule(commands, REGION);
        assert_eq!(describe(&result), "d5000 o-500 o0");
    }
}
