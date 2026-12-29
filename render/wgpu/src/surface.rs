pub mod buffers;
mod chunk;
mod commands;
pub mod mask;
pub mod target;

use crate::backend::RenderTargetMode;
use crate::blend::ComplexBlend;
use crate::buffer_pool::TexturePool;
use crate::filters::FilterSource;
use crate::mesh::Mesh;
use crate::pixel_bender::{ShaderMode, run_pixelbender_shader_impl};
use crate::surface::buffers::ChunkBuffers;
pub use crate::surface::commands::LayerRef;
use crate::surface::commands::chunk_blends;
use crate::utils::run_copy_pipeline;
use crate::utils::supported_sample_count;
use crate::{Descriptors, Pipelines};
use chunk::{Chunk, CommandRenderer};
use ruffle_render::commands::CommandList;
use ruffle_render::pixel_bender_support::{ImageInputTexture, PixelBenderShaderArgument};
use ruffle_render::quality::StageQuality;
use std::sync::Arc;
use target::{CommandTarget, PassEnd, PoolOrArcTexture};
use tracing::instrument;
use wgpu_profiler::Scope;

use crate::surface::mask::MaskState;
use chunk::ChunkBlendMode;

/// A complex blend whose layer and backdrop are ready, so that it only has to be drawn.
/// That's done at the start of the next pass on the target, rather than in its own pass.
struct PendingBlend {
    blend_mode: ComplexBlend,
    bind_group: wgpu::BindGroup,
    needs_stencil: bool,

    /// Keeps the layer from being reused by the texture pool until the blend is drawn.
    _layer: PoolOrArcTexture,
}

impl PendingBlend {
    /// `pass_has_stencil`: whether the pass has a stencil attachment,
    /// which it may have even if this blend doesn't need one.
    fn draw(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        descriptors: &Descriptors,
        pipelines: &Pipelines,
        mask_state: MaskState,
        pass_has_stencil: bool,
    ) {
        let pipeline = &pipelines.complex_blends[self.blend_mode];
        if pass_has_stencil {
            mask_state.apply_stencil_reference(render_pass);
            render_pass.set_pipeline(pipeline.pipeline_for(mask_state.mode));
        } else {
            render_pass.set_pipeline(pipeline.stencilless_pipeline());
        }
        render_pass.set_bind_group(2, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(
            0,
            descriptors
                .quad
                .vertex_buffer
                .slice(descriptors.quad.vertices_pos.clone()),
        );
        render_pass.set_index_buffer(
            descriptors.quad.index_buffer.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        render_pass.draw_indexed(descriptors.quad.indices_quad.clone(), 0, 0..1);
    }
}

/// How a pass on a target should end, given what comes after it.
fn pass_end_before(next: Option<&Chunk>) -> PassEnd {
    match next {
        Some(Chunk::Draw { .. }) => PassEnd::Continue,
        // Reads the target as its backdrop.
        Some(Chunk::Blend { .. }) => PassEnd::Resolve,
        None => PassEnd::Finish,
    }
}

#[derive(Debug)]
pub struct Surface {
    size: wgpu::Extent3d,
    quality: StageQuality,
    sample_count: u32,
    pipelines: Arc<Pipelines>,
    format: wgpu::TextureFormat,
}

impl Surface {
    pub fn new(
        descriptors: &Descriptors,
        quality: StageQuality,
        width: u32,
        height: u32,
        frame_buffer_format: wgpu::TextureFormat,
    ) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let sample_count = supported_sample_count(
            &descriptors.adapter,
            quality.sample_count(),
            frame_buffer_format,
        );
        let pipelines = descriptors.pipelines(sample_count, frame_buffer_format);
        Self {
            size,
            quality,
            sample_count,
            pipelines,
            format: frame_buffer_format,
        }
    }

    #[expect(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    pub fn draw_commands_and_copy_to<'encoder, 'global: 'encoder>(
        &self,
        frame_view: &wgpu::TextureView,
        render_target_mode: RenderTargetMode,
        descriptors: &'global Descriptors,
        staging_belt: &'global mut wgpu::util::StagingBelt,
        chunk_buffers: &'global mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'global Vec<Mesh>,
        commands: CommandList,
        layer: LayerRef<'encoder>,
        texture_pool: &'global mut TexturePool,
    ) {
        let target = self.draw_commands(
            render_target_mode,
            descriptors,
            meshes,
            commands,
            staging_belt,
            chunk_buffers,
            draw_encoder,
            layer,
            texture_pool,
        );

        run_copy_pipeline(
            descriptors,
            self.format,
            frame_view,
            target.color_view(),
            1,
            draw_encoder,
        );
    }

    #[expect(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    pub fn draw_commands<'encoder, 'global: 'encoder>(
        &self,
        render_target_mode: RenderTargetMode,
        descriptors: &'encoder Descriptors,
        meshes: &'encoder Vec<Mesh>,
        commands: CommandList,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        chunk_buffers: &'encoder mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
    ) -> CommandTarget {
        let target = CommandTarget::new(
            descriptors,
            texture_pool,
            self.size,
            self.format,
            self.sample_count,
            render_target_mode,
            draw_encoder,
        );

        let mut mask_state = MaskState::empty();
        let chunks = chunk_blends(
            commands,
            descriptors,
            staging_belt,
            chunk_buffers,
            draw_encoder,
            meshes,
            self.quality,
            target.width(),
            target.height(),
            match nearest_layer {
                LayerRef::Current => LayerRef::Parent(&target),
                layer => layer,
            },
            texture_pool,
        );

        let mut pending_blend: Option<PendingBlend> = None;
        let mut chunks = chunks.into_iter().peekable();
        while let Some(chunk) = chunks.next() {
            if let Chunk::Blend { .. } = chunk
                && let Some(blend) = pending_blend.take()
            {
                // This blend needs the result of the one before it as its backdrop.
                self.draw_pending_blend(
                    &blend,
                    &target,
                    descriptors,
                    draw_encoder,
                    texture_pool,
                    mask_state,
                    PassEnd::Resolve,
                );
            }

            match chunk {
                Chunk::Draw {
                    chunk,
                    needs_stencil,
                    chunk_buffer_builder,
                } => {
                    chunk_buffer_builder.copy_to(
                        staging_belt,
                        &descriptors.device,
                        draw_encoder,
                        chunk_buffers,
                    );
                    let pending_blend = pending_blend.take();
                    let needs_stencil =
                        needs_stencil || pending_blend.as_ref().is_some_and(|b| b.needs_stencil);
                    let pass_end = pass_end_before(chunks.peek());
                    let mut render_pass = draw_encoder.scoped_render_pass(
                        format!(
                            "Chunked draw calls {}",
                            if needs_stencil {
                                "(with stencil)"
                            } else {
                                "(Stencilless)"
                            }
                        ),
                        wgpu::RenderPassDescriptor {
                            color_attachments: &[target.color_attachments(pass_end)],
                            depth_stencil_attachment: if needs_stencil {
                                target.stencil_attachment(descriptors, texture_pool, pass_end)
                            } else {
                                None
                            },
                            ..Default::default()
                        },
                    );
                    render_pass.set_bind_group(0, target.globals().bind_group(), &[]);
                    render_pass.set_bind_group(1, &chunk_buffers.bind_group, &[]);
                    if let Some(blend) = &pending_blend {
                        blend.draw(
                            &mut render_pass,
                            descriptors,
                            &self.pipelines,
                            mask_state,
                            needs_stencil,
                        );
                    }
                    let mut renderer = CommandRenderer::new(
                        &self.pipelines,
                        chunk_buffers,
                        &mut mask_state,
                        needs_stencil,
                    );

                    for command in &chunk {
                        renderer.execute(&mut render_pass.scope(command.name()), command);
                    }
                }
                Chunk::Blend {
                    texture,
                    blend_mode: ChunkBlendMode::Shader(shader),
                    needs_stencil,
                } => {
                    assert!(!needs_stencil, "Shader blend mode not implemented in masks");
                    let parent_blend_buffer =
                        target.update_blend_buffer(descriptors, texture_pool, draw_encoder);
                    run_pixelbender_shader_impl(
                        descriptors,
                        shader,
                        ShaderMode::Filter,
                        &[
                            PixelBenderShaderArgument::ImageInput {
                                index: 0,
                                channels: 0xFF,
                                name: "background".to_string(),
                                texture: Some(ImageInputTexture::TextureRef(
                                    parent_blend_buffer.texture(),
                                )),
                            },
                            PixelBenderShaderArgument::ImageInput {
                                index: 1,
                                channels: 0xff,
                                name: "foreground".to_string(),
                                texture: Some(ImageInputTexture::TextureRef(texture.texture())),
                            },
                        ],
                        parent_blend_buffer.texture(),
                        draw_encoder,
                        target.color_attachments(pass_end_before(chunks.peek())),
                        target.sample_count(),
                        &FilterSource::for_entire_texture(texture.texture()),
                    )
                    .expect("Failed to run PixelBender blend mode");
                }
                Chunk::Blend {
                    texture,
                    blend_mode: ChunkBlendMode::Complex(blend_mode),
                    needs_stencil,
                } => {
                    let parent = match blend_mode {
                        ComplexBlend::Alpha | ComplexBlend::Erase => {
                            match nearest_layer {
                                LayerRef::None => {
                                    // An Alpha or Erase with no Layer above it should be ignored
                                    continue;
                                }
                                LayerRef::Current => &target,
                                LayerRef::Parent(layer) => layer,
                            }
                        }
                        _ => &target,
                    };

                    let parent_blend_buffer =
                        parent.update_blend_buffer(descriptors, texture_pool, draw_encoder);

                    let blend_bind_group =
                        descriptors
                            .device
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: create_debug_label!(
                                    "Complex blend binds {:?} {}",
                                    blend_mode,
                                    if needs_stencil {
                                        "(with stencil)"
                                    } else {
                                        "(Stencilless)"
                                    }
                                )
                                .as_deref(),
                                layout: &descriptors.bind_layouts.blend,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(
                                            parent_blend_buffer.view(),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::TextureView(
                                            texture.view(),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: wgpu::BindingResource::Sampler(
                                            descriptors.bitmap_samplers.get_sampler(false, false),
                                        ),
                                    },
                                ],
                            });

                    pending_blend = Some(PendingBlend {
                        blend_mode,
                        bind_group: blend_bind_group,
                        needs_stencil,
                        _layer: texture,
                    });
                }
            }
        }

        if let Some(blend) = pending_blend {
            self.draw_pending_blend(
                &blend,
                &target,
                descriptors,
                draw_encoder,
                texture_pool,
                mask_state,
                PassEnd::Finish,
            );
        }

        // If nothing happened, ensure it's cleared so we don't operate on garbage data
        target.ensure_resolved(draw_encoder);

        target
    }

    /// Draws a blend in a render pass of its own, for when nothing else is drawn right after it.
    #[expect(clippy::too_many_arguments)]
    fn draw_pending_blend(
        &self,
        blend: &PendingBlend,
        target: &CommandTarget,
        descriptors: &Descriptors,
        draw_encoder: &mut wgpu::CommandEncoder,
        texture_pool: &mut TexturePool,
        mask_state: MaskState,
        pass_end: PassEnd,
    ) {
        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!(
                "Complex blend {:?} {}",
                blend.blend_mode,
                if blend.needs_stencil {
                    "(with stencil)"
                } else {
                    "(Stencilless)"
                }
            )
            .as_deref(),
            color_attachments: &[target.color_attachments(pass_end)],
            depth_stencil_attachment: if blend.needs_stencil {
                target.stencil_attachment(descriptors, texture_pool, pass_end)
            } else {
                None
            },
            ..Default::default()
        });
        render_pass.set_bind_group(0, target.globals().bind_group(), &[]);
        blend.draw(
            &mut render_pass,
            descriptors,
            &self.pipelines,
            mask_state,
            blend.needs_stencil,
        );
    }

    pub fn quality(&self) -> StageQuality {
        self.quality
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    pub fn size(&self) -> wgpu::Extent3d {
        self.size
    }
}
