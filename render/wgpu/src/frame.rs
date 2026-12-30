//! Supersample the final frame after tessellation. This keeps a one-pixel
//! hairline one output pixel wide and leaves bitmap caches at their own sizes.
use ruffle_render::commands::{Command, CommandList};
use ruffle_render::matrix::Matrix;
use ruffle_render::quality::StageQuality;

pub(super) fn frame_size(quality: StageQuality, w: u32, h: u32, limit: u32) -> (u32, u32) {
    if quality != StageQuality::High16x16 || w == 0 || h == 0 {
        return (w, h);
    }
    // Approximate the highest non-linear mode with up to 2x per axis
    // and hardware MSAA. Never shrink a target that's already over budget.
    let scale = (f64::from(limit.min(4096)) / f64::from(w.max(h)))
        .min((12_000_000.0 / (f64::from(w) * f64::from(h))).sqrt())
        .clamp(1.0, 2.0);
    ((f64::from(w) * scale) as u32, (f64::from(h) * scale) as u32)
}

pub(super) fn scale_commands(commands: &mut CommandList, scale: Matrix) {
    for command in &mut commands.commands {
        match command {
            Command::RenderBitmap { transform, .. }
            | Command::RenderShape { transform, .. }
            | Command::RenderStage3D { transform, .. } => {
                transform.matrix = scale * transform.matrix;
            }
            Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. }
            | Command::DrawRect { matrix, .. } => *matrix = scale * *matrix,
            Command::Blend(list, _) => scale_commands(list, scale),
            Command::BlendBounded {
                commands, bounds, ..
            } => {
                *bounds = scale * *bounds;
                scale_commands(commands, scale);
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                scale_commands(maskee_commands, scale);
                scale_commands(mask_commands, scale);
            }
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn respects_pixel_budget_and_output_size() {
        let best = StageQuality::High16x16;
        assert_eq!(frame_size(best, 780, 742, 8192), (1560, 1484));
        assert_eq!(frame_size(best, 3000, 1500, 8192), (4096, 2048));
        assert_eq!(frame_size(best, 3000, 3000, 8192), (3464, 3464));
        assert_eq!(frame_size(best, 1500, 750, 2048), (2048, 1024));
        assert_eq!(frame_size(best, 4200, 2500, 8192), (4200, 2500));
        assert_eq!(frame_size(StageQuality::Best, 780, 742, 8192), (780, 742));
    }
}
